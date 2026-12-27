/*
    This file is part of darktable,
    Copyright (C) 2026 darktable developers.

    darktable is free software: you can redistribute it and/or modify
    it under the terms of the GNU General Public License as published by
    the Free Software Foundation, either version 3 of the License, or
    (at your option) any later version.

    darktable is distributed in the hope that it will be useful,
    but WITHOUT ANY WARRANTY; without even the implied warranty of
    MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the
    GNU General Public License for more details.

    You should have received a copy of the GNU General Public License
    along with darktable.  If not, see <http://www.gnu.org/licenses/>.
*/

/* capture-one style sessions: a session is a folder holding its own
 * library database (<name>.photodb) next to the four default
 * subdirectories Capture, Selects, Output, Trash. the database lives in
 * the folder, so renaming or moving the folder keeps the database; on
 * open the film roll paths stored in it are rebased onto the new folder.
 * renaming a folder inside the session still breaks the paths, as in
 * capture one. */

#include "common/session.h"
#include "common/collection.h"
#include "common/darktable.h"
#include "common/debug.h"
#include "common/file_location.h"
#include "common/image.h"
#include "common/image_cache.h"
#include "common/import_session.h"
#include "common/mipmap_cache.h"
#include "common/selection.h"
#include "common/undo.h"
#include "control/conf.h"
#include "control/control.h"
#include "control/jobs/control_jobs.h"
#include "control/progress.h"
#include "control/signal.h"
#include "develop/develop.h"
#include "develop/pixelpipe_cache.h"
#include "dtgtk/thumbtable.h"
#include "gui/gtk.h"
#include "libs/lib.h"
#include "views/view.h"

#ifdef __APPLE__
#include <malloc/malloc.h>
#elif defined(__GLIBC__)
#include <malloc.h>
#endif
#include <errno.h>
#include <gio/gio.h>
#include <gtk/gtk.h>
#include <sqlite3.h>
#include <stdlib.h>
#include <string.h>

static const gchar *_session_dirs[] = { "Capture", "Selects", "Output", "Trash", NULL };

static gchar *_active_root = NULL;

static gchar *_config_file(const gchar *name)
{
  char configdir[PATH_MAX] = { 0 };
  dt_loc_get_user_config_dir(configdir, sizeof(configdir));
  return g_build_filename(configdir, name, NULL);
}

static gchar *_canonical_root(const gchar *path)
{
  gchar *root = NULL;
  if(g_path_is_absolute(path))
    root = g_strdup(path);
  else
  {
    gchar *cwd = g_get_current_dir();
    root = g_build_filename(cwd, path, NULL);
    g_free(cwd);
  }
  char *resolved = realpath(root, NULL);
  if(resolved)
  {
    g_free(root);
    root = g_strdup(resolved);
    free(resolved);
  }
  gsize len = strlen(root);
  while(len > 1 && root[len - 1] == G_DIR_SEPARATOR)
    root[--len] = '\0';
  return root;
}

#define DT_SESSION_DB_EXT ".photodb"
/* sessions made before the extension was renamed still open */
#define DT_SESSION_DB_EXT_OLD ".darktamerdb"

/* is this the file name of a session database? */
gboolean dt_session_is_db_path(const gchar *path)
{
  if(!path) return FALSE;
  return g_str_has_suffix(path, DT_SESSION_DB_EXT)
         || g_str_has_suffix(path, DT_SESSION_DB_EXT_OLD);
}

/* the thumbnail cache of a session lives with its database, in the project
 * folder: "<project>/.cache/mipmaps.d/<mip>/<imgid>.jpg". the mipmap cache
 * appends ".d/<mip>/<imgid>.jpg" itself */
gchar *dt_session_db_cache_dir(const gchar *db_path)
{
  if(!dt_session_is_db_path(db_path)) return NULL;
  gchar *dir = g_path_get_dirname(db_path);
  gchar *cache = g_build_filename(dir, ".cache", "mipmaps", NULL);
  g_free(dir);
  return cache;
}

/* canonical session root for a session database file path (the folder
 * holding it), or NULL when path is not such a file */
gchar *dt_session_root_for_db(const gchar *db_path)
{
  if(!dt_session_is_db_path(db_path))
    return NULL;
  gchar *dir = g_path_get_dirname(db_path);
  gchar *root = _canonical_root(dir);
  g_free(dir);
  return root;
}

static gboolean _is_default_dir(const gchar *name)
{
  for(int i = 0; _session_dirs[i]; i++)
    if(!g_strcmp0(name, _session_dirs[i])) return TRUE;
  return FALSE;
}

static gchar *_db_in_root(const gchar *root)
{
  if(!root || !*root) return NULL;
  GDir *dir = g_dir_open(root, 0, NULL);
  if(!dir) return NULL;
  gchar *result = NULL;
  const gchar *extensions[] = { DT_SESSION_DB_EXT, DT_SESSION_DB_EXT_OLD };
  for(guint e = 0; e < G_N_ELEMENTS(extensions) && !result; e++)
  {
    const gchar *name;
    g_dir_rewind(dir);
    while((name = g_dir_read_name(dir)) != NULL)
    {
      if(!g_str_has_suffix(name, extensions[e])) continue;
      gchar *path = g_build_filename(root, name, NULL);
      if(g_file_test(path, G_FILE_TEST_IS_REGULAR))
      {
        result = path;
        break;
      }
      g_free(path);
    }
  }
  g_dir_close(dir);
  return result;
}

gchar *dt_session_db_path(const gchar *root)
{
  return _db_in_root(root);
}

gboolean dt_session_ensure_layout(const gchar *root)
{
  if(!root || !*root) return FALSE;
  if(g_mkdir_with_parents(root, 0755) != 0) return FALSE;
  for(int i = 0; _session_dirs[i]; i++)
  {
    gchar *sub = g_build_filename(root, _session_dirs[i], NULL);
    const gboolean ok = g_mkdir_with_parents(sub, 0755) == 0;
    g_free(sub);
    if(!ok) return FALSE;
  }
  return TRUE;
}

static gchar *_session_db_name(const gchar *root)
{
  gchar *base = g_path_get_basename(root);
  gchar *name = g_strdup_printf("%s" DT_SESSION_DB_EXT, (base && *base) ? base : "session");
  gchar *path = g_build_filename(root, name, NULL);
  g_free(base);
  g_free(name);
  return path;
}

static gchar *_read_session_id(const gchar *db_path)
{
  if(!db_path || !g_file_test(db_path, G_FILE_TEST_EXISTS)) return NULL;
  sqlite3 *db = NULL;
  gchar *id = NULL;
  if(sqlite3_open_v2(db_path, &db, SQLITE_OPEN_READONLY, NULL) == SQLITE_OK)
  {
    sqlite3_stmt *stmt = NULL;
    if(sqlite3_prepare_v2(db, "SELECT value FROM db_info WHERE key='session_id'",
                          -1, &stmt, NULL) == SQLITE_OK)
    {
      if(sqlite3_step(stmt) == SQLITE_ROW)
        id = g_strdup((const gchar *)sqlite3_column_text(stmt, 0));
      sqlite3_finalize(stmt);
    }
  }
  if(db) sqlite3_close(db);
  return id;
}

static void _write_list(GString *out)
{
  gchar *list_path = _config_file("sessions.list");
  g_file_set_contents(list_path, out->str, -1, NULL);
  g_free(list_path);
}

static void _write_last_file(const gchar *root, const gchar *id)
{
  gchar *last = _config_file("session-last");
  gchar *body = g_strdup_printf("%s\n%s\n", id ? id : "", root);
  g_file_set_contents(last, body, -1, NULL);
  g_free(body);
  g_free(last);

  /* the registered session list stays unique and alive, the session opened
   * last coming first */
  gchar *list_path = _config_file("sessions.list");
  gchar *contents = NULL;
  if(!g_file_get_contents(list_path, &contents, NULL, NULL)) contents = g_strdup("");
  gchar **lines = g_strsplit(contents, "\n", -1);
  GString *out = g_string_new(NULL);
  g_string_append_printf(out, "%s\n", root);
  for(gchar **l = lines; l && *l; l++)
  {
    if(!**l || !strcmp(*l, root)) continue;
    if(g_file_test(*l, G_FILE_TEST_IS_DIR))
      g_string_append_printf(out, "%s\n", *l);
  }
  g_strfreev(lines);
  g_free(contents);
  g_free(list_path);
  _write_list(out);
  g_string_free(out, TRUE);
}

/* replace the from entry by to in the session list, keeping one copy */
static void _rewrite_list(const gchar *from, const gchar *to)
{
  gchar *list_path = _config_file("sessions.list");
  gchar *contents = NULL;
  if(!g_file_get_contents(list_path, &contents, NULL, NULL)) contents = g_strdup("");
  gchar **lines = g_strsplit(contents, "\n", -1);
  GString *out = g_string_new(NULL);
  gboolean replaced = FALSE;
  for(gchar **l = lines; l && *l; l++)
  {
    if(!**l) continue;
    if(!strcmp(*l, from))
    {
      if(!replaced) g_string_append_printf(out, "%s\n", to);
      replaced = TRUE;
    }
    else if(replaced || strcmp(*l, to))
      g_string_append_printf(out, "%s\n", *l);
  }
  g_strfreev(lines);
  g_free(contents);
  g_free(list_path);
  _write_list(out);
  g_string_free(out, TRUE);
}

static gchar *_find_session_by_id(const gchar *dir, const gchar *id, int depth)
{
  if(!dir || !id || !*id || depth < 0) return NULL;
  gchar *db = _db_in_root(dir);
  if(db)
  {
    gchar *found_id = _read_session_id(db);
    const gboolean match = found_id && !strcmp(found_id, id);
    g_free(found_id);
    if(match) return db;
    g_free(db);
  }
  if(depth == 0) return NULL;
  GDir *d = g_dir_open(dir, 0, NULL);
  if(!d) return NULL;
  gchar *result = NULL;
  const gchar *name;
  while((name = g_dir_read_name(d)) != NULL)
  {
    if(name[0] == '.' || _is_default_dir(name)) continue;
    gchar *child = g_build_filename(dir, name, NULL);
    if(g_file_test(child, G_FILE_TEST_IS_DIR))
    {
      result = _find_session_by_id(child, id, depth - 1);
      if(result)
      {
        g_free(child);
        break;
      }
    }
    g_free(child);
  }
  g_dir_close(d);
  return result;
}

static gchar *_relocate_root(const gchar *old_root, const gchar *id)
{
  if(!id || !*id) return NULL;
  gchar *parent = g_path_get_dirname(old_root);
  gchar *db = _find_session_by_id(parent, id, 2);
  g_free(parent);
  if(!db) return NULL;
  gchar *root = g_path_get_dirname(db);
  g_free(db);
  return root;
}

static gboolean _matches_session_folder(const gchar *root,
                                        const gchar *folder)
{
  if(!strcmp(root, folder)) return TRUE;
  const size_t len = strlen(root);
  if(strncmp(folder, root, len) || folder[len] != G_DIR_SEPARATOR) return FALSE;
  const gchar *rest = folder + len + 1;
  const gchar *slash = strchr(rest, G_DIR_SEPARATOR);
  gchar *first = slash ? g_strndup(rest, slash - rest) : g_strdup(rest);
  gboolean match = _is_default_dir(first);
  if(!match && slash)
  {
    gchar *base = g_path_get_basename(root);
    if(!strcmp(first, base))
    {
      const gchar *rest2 = slash + 1;
      const gchar *slash2 = strchr(rest2, G_DIR_SEPARATOR);
      gchar *second = slash2 ? g_strndup(rest2, slash2 - rest2) : g_strdup(rest2);
      match = _is_default_dir(second);
      g_free(second);
    }
    g_free(base);
  }
  g_free(first);
  return match;
}

static gchar *_normalize_folder(const gchar *root, const gchar *folder)
{
  if(g_file_test(folder, G_FILE_TEST_IS_DIR)) return g_strdup(folder);
  const size_t len = strlen(root);
  if(strncmp(folder, root, len) || folder[len] != G_DIR_SEPARATOR)
    return g_strdup(folder);
  const gchar *rest = folder + len + 1;
  gchar *base = g_path_get_basename(root);
  const gchar *use = rest;
  if(g_str_has_prefix(rest, base) && rest[strlen(base)] == G_DIR_SEPARATOR)
    use = rest + strlen(base) + 1;
  g_free(base);
  gchar *result = g_build_filename(root, use, NULL);
  return result;
}

static gboolean _sqlite_has_column(sqlite3 *db,
                                   const gchar *schema,
                                   const gchar *table,
                                   const gchar *column)
{
  gchar *sql = g_strdup_printf("PRAGMA %s.table_info(\"%s\")", schema, table);
  sqlite3_stmt *stmt = NULL;
  gboolean found = FALSE;
  if(sqlite3_prepare_v2(db, sql, -1, &stmt, NULL) == SQLITE_OK)
  {
    while(sqlite3_step(stmt) == SQLITE_ROW)
    {
      const gchar *name = (const gchar *)sqlite3_column_text(stmt, 1);
      if(name && !strcmp(name, column))
      {
        found = TRUE;
        break;
      }
    }
    sqlite3_finalize(stmt);
  }
  g_free(sql);
  return found;
}

static gchar *_legacy_library_path(const gchar *configdir)
{
  const gchar *db = dt_conf_get_string_const("database");
  if(!db || !*db || !strcmp(db, ":memory:")) return NULL;
  if(g_path_is_absolute(db)) return g_strdup(db);
  return g_build_filename(configdir, db, NULL);
}

static gboolean _extract_legacy_session(const gchar *configdir,
                                        const gchar *root,
                                        const gchar *dest)
{
  gchar *legacy = _legacy_library_path(configdir);
  if(!legacy || !g_file_test(legacy, G_FILE_TEST_EXISTS))
  {
    g_free(legacy);
    return FALSE;
  }
  if(!strcmp(legacy, dest))
  {
    g_free(legacy);
    return FALSE;
  }

  sqlite3 *src = NULL;
  if(sqlite3_open_v2(legacy, &src, SQLITE_OPEN_READONLY, NULL) != SQLITE_OK)
  {
    if(src) sqlite3_close(src);
    g_free(legacy);
    return FALSE;
  }

  /* collect film rolls belonging to this session */
  GArray *film_ids = g_array_new(FALSE, FALSE, sizeof(int));
  GPtrArray *folders = g_ptr_array_new_with_free_func(g_free);
  sqlite3_stmt *stmt = NULL;
  if(sqlite3_prepare_v2(src, "SELECT id, folder FROM film_rolls", -1, &stmt, NULL)
     == SQLITE_OK)
  {
    while(sqlite3_step(stmt) == SQLITE_ROW)
    {
      const int id = sqlite3_column_int(stmt, 0);
      const gchar *folder = (const gchar *)sqlite3_column_text(stmt, 1);
      if(!folder || !_matches_session_folder(root, folder)) continue;
      gchar *normalized = _normalize_folder(root, folder);
      g_array_append_val(film_ids, id);
      g_ptr_array_add(folders, normalized);
    }
    sqlite3_finalize(stmt);
  }
  sqlite3_close(src);

  if(film_ids->len == 0)
  {
    g_array_free(film_ids, TRUE);
    g_ptr_array_free(folders, TRUE);
    g_free(legacy);
    return FALSE;
  }

  sqlite3 *db = NULL;
  if(sqlite3_open(dest, &db) != SQLITE_OK)
  {
    if(db) sqlite3_close(db);
    g_array_free(film_ids, TRUE);
    g_ptr_array_free(folders, TRUE);
    g_free(legacy);
    return FALSE;
  }
  sqlite3_exec(db, "PRAGMA foreign_keys = OFF", NULL, NULL, NULL);
  gchar *attach = sqlite3_mprintf("ATTACH DATABASE %Q AS legacy", legacy);
  int rc = sqlite3_exec(db, attach, NULL, NULL, NULL);
  sqlite3_free(attach);
  if(rc != SQLITE_OK)
  {
    sqlite3_close(db);
    g_unlink(dest);
    g_array_free(film_ids, TRUE);
    g_ptr_array_free(folders, TRUE);
    g_free(legacy);
    return FALSE;
  }

  gboolean ok = TRUE;

  /* create the tables first, indexes and triggers after the rows */
  if(sqlite3_prepare_v2(db,
                        "SELECT name, sql FROM legacy.sqlite_master"
                        " WHERE type = 'table' AND sql IS NOT NULL"
                        "   AND name NOT LIKE 'sqlite_%'",
                        -1, &stmt, NULL) == SQLITE_OK)
  {
    GPtrArray *tables = g_ptr_array_new_with_free_func(g_free);
    while(sqlite3_step(stmt) == SQLITE_ROW)
    {
      const gchar *name = (const gchar *)sqlite3_column_text(stmt, 0);
      const gchar *sql = (const gchar *)sqlite3_column_text(stmt, 1);
      g_ptr_array_add(tables, g_strdup(name));
      if(sqlite3_exec(db, sql, NULL, NULL, NULL) != SQLITE_OK)
      {
        gchar *err = sqlite3_mprintf("%s", sqlite3_errmsg(db));
        dt_print(DT_DEBUG_ALWAYS, "[session] cannot create %s: %s", name, err ? err : "");
        sqlite3_free(err);
        ok = FALSE;
        break;
      }
    }
    sqlite3_finalize(stmt);

    /* film_rolls: only the ones belonging to the session, with their
       stored paths normalized to the current session folder */
    sqlite3_stmt *ins = NULL;
    sqlite3_stmt *upd = NULL;
    if(ok && sqlite3_prepare_v2(db,
                                "INSERT INTO main.film_rolls SELECT * FROM legacy.film_rolls WHERE id = ?1",
                                -1, &ins, NULL) == SQLITE_OK
       && sqlite3_prepare_v2(db,
                             "UPDATE main.film_rolls SET folder = ?1 WHERE id = ?2",
                             -1, &upd, NULL) == SQLITE_OK)
    {
      for(guint i = 0; i < film_ids->len; i++)
      {
        const int id = g_array_index(film_ids, int, i);
        const gchar *folder = g_ptr_array_index(folders, i);
        sqlite3_reset(ins);
        sqlite3_bind_int(ins, 1, id);
        if(sqlite3_step(ins) != SQLITE_DONE)
        {
          ok = FALSE;
          break;
        }
        sqlite3_reset(upd);
        sqlite3_bind_text(upd, 1, folder, -1, SQLITE_TRANSIENT);
        sqlite3_bind_int(upd, 2, id);
        if(sqlite3_step(upd) != SQLITE_DONE)
        {
          ok = FALSE;
          break;
        }
      }
    }
    else
      ok = FALSE;
    if(ins) sqlite3_finalize(ins);
    if(upd) sqlite3_finalize(upd);

    /* images and everything keyed by image id */
    for(guint i = 0; ok && i < tables->len; i++)
    {
      const gchar *name = g_ptr_array_index(tables, i);
      if(!strcmp(name, "film_rolls")) continue;
      gchar *quoted = sqlite3_mprintf("\"%w\"", name);
      gchar *sql = NULL;
      if(!strcmp(name, "images"))
        sql = g_strdup_printf("INSERT INTO main.%s SELECT * FROM legacy.%s"
                              " WHERE film_id IN (SELECT id FROM main.film_rolls)",
                              quoted, quoted);
      else if(_sqlite_has_column(db, "legacy", name, "imgid"))
        sql = g_strdup_printf("INSERT INTO main.%s SELECT * FROM legacy.%s"
                              " WHERE imgid IN (SELECT id FROM main.images)",
                              quoted, quoted);
      else if(!strcmp(name, "meta_data"))
        sql = g_strdup_printf("INSERT INTO main.%s SELECT * FROM legacy.%s"
                              " WHERE id IN (SELECT id FROM main.images)",
                              quoted, quoted);
      else
        sql = g_strdup_printf("INSERT INTO main.%s SELECT * FROM legacy.%s",
                              quoted, quoted);
      if(sqlite3_exec(db, sql, NULL, NULL, NULL) != SQLITE_OK)
      {
        dt_print(DT_DEBUG_ALWAYS, "[session] cannot copy table %s: %s",
                 name, sqlite3_errmsg(db));
        ok = FALSE;
      }
      g_free(sql);
      sqlite3_free(quoted);
    }
    if(ok)
    {
      if(sqlite3_prepare_v2(db,
                            "SELECT sql FROM legacy.sqlite_master"
                            " WHERE type IN ('index', 'trigger') AND sql IS NOT NULL",
                            -1, &stmt, NULL) == SQLITE_OK)
      {
        while(sqlite3_step(stmt) == SQLITE_ROW)
        {
          const gchar *sql = (const gchar *)sqlite3_column_text(stmt, 0);
          if(sqlite3_exec(db, sql, NULL, NULL, NULL) != SQLITE_OK)
          {
            dt_print(DT_DEBUG_ALWAYS, "[session] cannot create index: %s",
                     sqlite3_errmsg(db));
            ok = FALSE;
            break;
          }
        }
        sqlite3_finalize(stmt);
      }
    }
    g_ptr_array_free(tables, TRUE);
  }
  else
    ok = FALSE;

  sqlite3_exec(db, "DETACH DATABASE legacy", NULL, NULL, NULL);
  sqlite3_close(db);
  g_array_free(film_ids, TRUE);
  g_ptr_array_free(folders, TRUE);
  g_free(legacy);

  if(!ok)
  {
    g_unlink(dest);
    return FALSE;
  }
  return TRUE;
}

/* the database file carries the folder name: <name>.photodb. the thumbnail
 * cache is the project's .cache folder, which keeps its name */
static void _rename_session_db(const gchar *root)
{
  gchar *db = _db_in_root(root);
  if(!db) return;
  gchar *base = g_path_get_basename(root);
  gchar *name = g_strdup_printf("%s" DT_SESSION_DB_EXT, base);
  const gboolean needed = strcmp(g_path_get_basename(db), name) != 0;
  gchar *target = g_build_filename(root, name, NULL);
  if(needed && !g_file_test(target, G_FILE_TEST_EXISTS))
    g_rename(db, target);
  g_free(target);
  g_free(name);
  g_free(base);
  g_free(db);
}

/* rename recorded by dt_session_rename() for the open session, done here
 * so that no database is open while its folder and file move */
/* the rename recorded for the open session, if any */
static gboolean _pending_rename(gchar **from, gchar **to)
{
  *from = *to = NULL;
  gchar *pending = _config_file("session-pending-rename");
  gchar *contents = NULL;
  if(!g_file_get_contents(pending, &contents, NULL, NULL))
  {
    g_free(pending);
    return FALSE;
  }
  g_free(pending);
  gchar **lines = g_strsplit(contents, "\n", -1);
  g_free(contents);
  if(g_strv_length(lines) >= 2 && lines[0][0] && lines[1][0])
  {
    *from = g_strdup(lines[0]);
    *to = g_strdup(lines[1]);
  }
  g_strfreev(lines);
  return *from != NULL;
}

/* recorded by dt_session_rename() for the open session, done while no
 * database is open: before the first open, or during a session switch */
static void _apply_pending_rename(void)
{
  gchar *from = NULL, *to = NULL;
  if(!_pending_rename(&from, &to)) return;
  gchar *pending = _config_file("session-pending-rename");
  g_unlink(pending);
  g_free(pending);

  if(!g_file_test(to, G_FILE_TEST_EXISTS)) g_rename(from, to);
  if(g_file_test(to, G_FILE_TEST_IS_DIR))
  {
    _rename_session_db(to);
    _rewrite_list(from, to);
  }
  g_free(from);
  g_free(to);
}

gboolean dt_session_resolve_startup(const gchar *configdir,
                                    const gchar *cli_root,
                                    gchar **db_path)
{
  if(db_path) *db_path = NULL;
  _apply_pending_rename();
  gchar *root = NULL;
  gchar *stored_id = NULL;

  if(cli_root && *cli_root)
    root = _canonical_root(cli_root);
  else
  {
    gchar *last = _config_file("session-last");
    gchar *contents = NULL;
    if(g_file_get_contents(last, &contents, NULL, NULL))
    {
      gchar **lines = g_strsplit(contents, "\n", -1);
      stored_id = g_strdup(lines[0] ? lines[0] : "");
      if(lines[0] && lines[1] && lines[1][0])
        root = g_strdup(lines[1]);
      g_strfreev(lines);
      g_free(contents);
    }
    g_free(last);
  }

  if(!root)
  {
    g_free(stored_id);
    return FALSE;
  }

  if(!g_file_test(root, G_FILE_TEST_IS_DIR))
  {
    if(cli_root)
    {
      if(!dt_session_ensure_layout(root))
      {
        g_free(root);
        g_free(stored_id);
        return FALSE;
      }
    }
    else
    {
      gchar *relocated = _relocate_root(root, stored_id);
      if(!relocated)
      {
        g_free(root);
        g_free(stored_id);
        return FALSE;
      }
      g_free(root);
      root = relocated;
      dt_print(DT_DEBUG_ALWAYS, "[session] relocated renamed session to %s", root);
    }
  }

  dt_session_ensure_layout(root);
  gchar *db = _db_in_root(root);
  if(!db)
  {
    db = _session_db_name(root);
    if(!g_file_test(db, G_FILE_TEST_EXISTS))
    {
      if(!_extract_legacy_session(configdir, root, db))
      {
        g_free(db);
        db = _session_db_name(root);
      }
    }
  }

  if(!db)
  {
    g_free(root);
    g_free(stored_id);
    return FALSE;
  }

  g_free(_active_root);
  _active_root = root;
  g_free(stored_id);
  if(db_path) *db_path = db;
  else g_free(db);
  return TRUE;
}

gboolean dt_session_is_active(void)
{
  return _active_root != NULL;
}

const gchar *dt_session_active_root(void)
{
  return _active_root;
}

static void _db_exec(sqlite3 *db, const gchar *sql)
{
  if(sqlite3_exec(db, sql, NULL, NULL, NULL) != SQLITE_OK)
    dt_print(DT_DEBUG_ALWAYS, "[session] sql failed: %s", sqlite3_errmsg(db));
}

void dt_session_after_open(const struct dt_database_t *dt_db)
{
  if(!_active_root) return;
  sqlite3 *db = dt_database_get(dt_db);
  if(!db) return;

  _db_exec(db,
           "CREATE TABLE IF NOT EXISTS main.db_info (key VARCHAR PRIMARY KEY, value VARCHAR)");

  gchar *old_root = NULL;
  gchar *session_id = NULL;
  sqlite3_stmt *stmt = NULL;
  if(sqlite3_prepare_v2(db, "SELECT key, value FROM main.db_info"
                            " WHERE key IN ('session_id', 'session_root')",
                        -1, &stmt, NULL) == SQLITE_OK)
  {
    while(sqlite3_step(stmt) == SQLITE_ROW)
    {
      const gchar *key = (const gchar *)sqlite3_column_text(stmt, 0);
      const gchar *val = (const gchar *)sqlite3_column_text(stmt, 1);
      if(!g_strcmp0(key, "session_id")) session_id = g_strdup(val);
      else if(!g_strcmp0(key, "session_root")) old_root = g_strdup(val);
    }
    sqlite3_finalize(stmt);
  }

  if(old_root && strcmp(old_root, _active_root))
  {
    if(sqlite3_prepare_v2(db,
                          "UPDATE main.film_rolls SET folder = ?1 || substr(folder, length(?2) + 1)"
                          " WHERE folder = ?2 OR substr(folder, 1, length(?2) + 1) = ?2 || '/'",
                          -1, &stmt, NULL) == SQLITE_OK)
    {
      sqlite3_bind_text(stmt, 1, _active_root, -1, SQLITE_TRANSIENT);
      sqlite3_bind_text(stmt, 2, old_root, -1, SQLITE_TRANSIENT);
      sqlite3_step(stmt);
      sqlite3_finalize(stmt);
    }
  }
  g_free(old_root);

  if(!session_id || !*session_id)
  {
    g_free(session_id);
    session_id = g_uuid_string_random();
  }
  if(sqlite3_prepare_v2(db,
                        "INSERT OR REPLACE INTO main.db_info (key, value) VALUES"
                        " ('session_id', ?1), ('session_root', ?2), ('session_layout', '1')",
                        -1, &stmt, NULL) == SQLITE_OK)
  {
    sqlite3_bind_text(stmt, 1, session_id, -1, SQLITE_TRANSIENT);
    sqlite3_bind_text(stmt, 2, _active_root, -1, SQLITE_TRANSIENT);
    sqlite3_step(stmt);
    sqlite3_finalize(stmt);
  }

  _write_last_file(_active_root, session_id);
  g_free(session_id);
}

/* filters belong to the library they were set in: a rule like "rating >= 1"
   from the library being left must not hide the images of the session
   opened next. clearing the rule text (not only the off flag) leaves the
   toolbar showing the same all-images filter the query runs */
static void _session_clear_filters(void)
{
  int n_filters = dt_conf_get_int("plugins/lighttable/filtering/num_rules");
  if(n_filters < 0) n_filters = 0;
  if(n_filters > 10) n_filters = 10;
  for(int i = 0; i < n_filters; i++)
  {
    char confname[64];
    snprintf(confname, sizeof(confname), "plugins/lighttable/filtering/string%1d", i);
    dt_conf_set_string(confname, "");
    snprintf(confname, sizeof(confname), "plugins/lighttable/filtering/top%1d", i);
    const int top = dt_conf_get_int(confname);
    // only panel rules carry an off flag; a toolbar rule is on whenever it has text
    snprintf(confname, sizeof(confname), "plugins/lighttable/filtering/off%1d", i);
    dt_conf_set_int(confname, top ? 0 : 1);
  }
}

gchar *dt_session_root_for_path(const gchar *path)
{
  if(!path || !*path) return NULL;
  gchar *start = g_path_get_dirname(path);
  gchar *cur = g_strdup(start);
  gchar *result = NULL;
  while(cur)
  {
    gchar *base = g_path_get_basename(cur);
    const gboolean default_dir = _is_default_dir(base);
    g_free(base);
    if(default_dir)
    {
      result = g_path_get_dirname(cur);
      break;
    }
    gchar *db = _db_in_root(cur);
    if(db)
    {
      g_free(db);
      result = g_strdup(cur);
      break;
    }
    gchar *parent = g_path_get_dirname(cur);
    if(!strcmp(parent, cur))
    {
      g_free(parent);
      break;
    }
    g_free(cur);
    cur = parent;
  }
  if(!result) result = g_strdup(start);
  g_free(cur);
  g_free(start);
  gchar *canonical = _canonical_root(result);
  g_free(result);
  return canonical;
}

gboolean dt_session_set_last(const gchar *root)
{
  if(!root || !*root) return FALSE;
  gchar *canonical = _canonical_root(root);
  if(!g_file_test(canonical, G_FILE_TEST_IS_DIR))
  {
    g_free(canonical);
    return FALSE;
  }
  gchar *db = _db_in_root(canonical);
  gchar *id = db ? _read_session_id(db) : NULL;
  _write_last_file(canonical, id);
  g_free(id);
  g_free(db);
  g_free(canonical);
  return TRUE;
}

void dt_session_clear_last(void)
{
  gchar *last = _config_file("session-last");
  g_unlink(last);
  g_free(last);
}

GList *dt_session_list(void)
{
  GList *result = NULL;
  gchar *path = _config_file("sessions.list");
  gchar *contents = NULL;
  if(g_file_get_contents(path, &contents, NULL, NULL))
  {
    gchar **lines = g_strsplit(contents, "\n", -1);
    for(gchar **l = lines; l && *l; l++)
    {
      if(!**l) continue;
      if(!g_list_find_custom(result, *l, (GCompareFunc)g_strcmp0))
        result = g_list_append(result, g_strdup(*l));
    }
    g_strfreev(lines);
    g_free(contents);
  }
  g_free(path);
  return result;
}

static void _write_pending_import(const gchar *datetime_override,
                                  const gchar *mode,
                                  const gchar *filmroll_dir,
                                  GList *paths)
{
  gchar *pending = _config_file("session-pending-import");
  GString *body = g_string_new(NULL);
  g_string_append_printf(body, "%s\n%s\n%s\n", datetime_override ? datetime_override : "",
                         mode, filmroll_dir ? filmroll_dir : "");
  for(GList *l = paths; l; l = g_list_next(l))
  {
    const gchar *path = (const gchar *)l->data;
    if(!path || !*path) continue;
    gchar *canonical = _canonical_root(path);
    g_string_append_printf(body, "%s\n", canonical);
    g_free(canonical);
  }
  g_file_set_contents(pending, body->str, -1, NULL);
  g_string_free(body, TRUE);
  g_free(pending);
}

/* a modal dialog (preferences, rename, import, ...) runs its own main loop
 * on top of the lighttable: switching the library underneath it is unsafe */
static gboolean _session_modal_open(void)
{
  gboolean open = FALSE;
  GList *tops = gtk_window_list_toplevels();
  for(GList *l = tops; l; l = l->next)
  {
    GtkWidget *w = l->data;
    if(GTK_IS_DIALOG(w) && gtk_widget_get_visible(w) && gtk_window_get_modal(GTK_WINDOW(w)))
    {
      open = TRUE;
      break;
    }
  }
  g_list_free(tops);
  return open;
}

/* guards against a switch requested from inside the event pump of another */
static gboolean _switching = FALSE;

/* lets the main loop paint the progress element and process pending draws */
static void _session_pump_events(void)
{
  if(!darktable.gui) return;
  dt_gui_process_events();
}

static void _session_progress(dt_progress_t *progress, const gchar *message, const double value)
{
  if(!progress) return;
  if(message) dt_control_progress_set_message(progress, message);
  dt_control_progress_set_progress(progress, value);
  _session_pump_events();
}

/* generating a thumbnail from a raw takes a second or two. the images of
 * the first pages get their jobs queued before the lighttable is told
 * about the new collection, so they are being worked on while the table
 * shows its placeholders, instead of each starting only when first drawn */
static void _session_prefetch_thumbs(void)
{
  dt_thumbtable_t *table = dt_ui_thumbtable(darktable.gui->ui);
  if(!table || !darktable.mipmap_cache || !darktable.gui->ppd) return;

  /* what the table shows first: a page after its own geometry */
  int count = 60;
  if(table->thumbs_per_row > 0 && table->thumb_size > 0 && table->thumbs_area.height > 0)
  {
    const int rows = (table->thumbs_area.height + table->thumb_size - 1) / table->thumb_size + 1;
    count = CLAMP(table->thumbs_per_row * rows, 12, 240);
  }

  sqlite3_stmt *stmt = NULL;
  DT_DEBUG_SQLITE3_PREPARE_V2(dt_database_get(darktable.db),
                              "SELECT imgid FROM memory.collected_images LIMIT ?1",
                              -1, &stmt, NULL);
  DT_DEBUG_SQLITE3_BIND_INT(stmt, 1, count);
  const int px = MAX(32, (table->thumb_size > 0 ? table->thumb_size : 200) - 8)
                 * darktable.gui->ppd;
  const dt_mipmap_size_t mip = dt_mipmap_cache_get_matching_size(px, px);
  /* the queue keeps a limited number of jobs: no point asking for more */
  int queued = 0;
  while(queued < 24 && sqlite3_step(stmt) == SQLITE_ROW)
  {
    dt_mipmap_cache_get(NULL, sqlite3_column_int(stmt, 0), mip, DT_MIPMAP_PREFETCH, 'r');
    queued++;
  }
  sqlite3_finalize(stmt);
}

static void _delete_tree(const gchar *path)
{
  if(!path || !*path) return;
  if(g_file_test(path, G_FILE_TEST_IS_SYMLINK))
  {
    g_unlink(path);
    return;
  }
  if(!g_file_test(path, G_FILE_TEST_IS_DIR))
  {
    g_unlink(path);
    return;
  }
  GDir *dir = g_dir_open(path, 0, NULL);
  if(dir)
  {
    const gchar *name;
    while((name = g_dir_read_name(dir)) != NULL)
    {
      gchar *child = g_build_filename(path, name, NULL);
      _delete_tree(child);
      g_free(child);
    }
    g_dir_close(dir);
  }
  g_rmdir(path);
}

/* a moved session can leave an empty-looking old root behind: the thumbnail
 * cache may write to its old cachedir before the switch resets it */
static void _remove_cache_only_root(const gchar *root)
{
  if(!root || !g_file_test(root, G_FILE_TEST_IS_DIR)) return;
  GDir *dir = g_dir_open(root, 0, NULL);
  if(!dir) return;
  gboolean only = TRUE;
  const gchar *name;
  while((name = g_dir_read_name(dir)) != NULL)
  {
    if(!strcmp(name, ".cache") || !strcmp(name, ".DS_Store")) continue;
    only = FALSE;
    break;
  }
  g_dir_close(dir);
  if(!only) return;
  gchar *cache = g_build_filename(root, ".cache", NULL);
  _delete_tree(cache);
  g_free(cache);
  gchar *ds_store = g_build_filename(root, ".DS_Store", NULL);
  g_unlink(ds_store);
  g_free(ds_store);
  g_rmdir(root);
}

gboolean dt_session_switch(const gchar *root)
{
  if(_switching) return FALSE;
  if(!root || !*root || !darktable.db || !darktable.gui
     || !g_atomic_int_get(&darktable.gui_running))
    return FALSE;
  gchar *canonical = _canonical_root(root);
  /* the open session may be renamed on the way: its folder appears once
   * the library is closed and the folder moved */
  gchar *rename_from = NULL, *rename_to = NULL;
  gchar *moved_from = NULL;
  const gboolean renaming = _pending_rename(&rename_from, &rename_to)
                            && rename_to && !strcmp(rename_to, canonical);
  if(!g_file_test(canonical, G_FILE_TEST_IS_DIR) && !renaming)
  {
    g_free(canonical);
    g_free(rename_from);
    g_free(rename_to);
    return FALSE;
  }
  if(_active_root && !strcmp(canonical, _active_root))
  {
    g_free(canonical);
    g_free(rename_from);
    g_free(rename_to);
    return TRUE;
  }

  /* everything that holds imgids of the open library has to be idle first.
   * a busy thumbnail generation must not block a switch: those jobs are
   * image loads, read-only, and their results just land in a cache that is
   * about to be dropped */
  if(dt_control_jobs_busy() || _session_modal_open())
  {
    g_free(canonical);
    g_free(rename_from);
    g_free(rename_to);
    return FALSE;
  }

  _switching = TRUE;
  /* show the switch in the background jobs list, bottom left, and let it
   * repaint between the steps (this runs on the gui thread) */
  dt_progress_t *progress = dt_control_progress_create(TRUE, _("switching session"));
  _session_progress(progress, _("switching session"), 0.04);

  dt_print(DT_DEBUG_ALWAYS, "[session] switching to %s", canonical);

  /* nothing of the darkroom or map view survives a library change */
  if(dt_view_get_current() != DT_VIEW_LIGHTTABLE)
    dt_view_manager_switch(darktable.view_manager, "lighttable");
  /* the crawler reads the library from its own thread: let it finish its
   * current image, but keep the gui alive while it does */
  dt_stop_backthumbs_crawler(FALSE);
  for(int i = 0; i < 1000 && darktable.backthumbs.state == DT_JOB_STATE_CANCELLED; i++)
  {
    _session_pump_events();
    g_usleep(10000);
  }

  /* drop state that points at images of the old library */
  if(darktable.undo) dt_undo_clear(darktable.undo, DT_UNDO_ALL);
  if(darktable.selection) dt_selection_clear(darktable.selection);
  dt_develop_t *dev = darktable.develop;
  if(dev)
  {
    if(dev->preview_pipe) dt_dev_pixelpipe_cache_flush(dev->preview_pipe);
    if(dev->preview2.pipe) dt_dev_pixelpipe_cache_flush(dev->preview2.pipe);
    if(dev->full.pipe) dt_dev_pixelpipe_cache_flush(dev->full.pipe);
  }

  _session_progress(progress, _("switching session"), 0.22);

  /* the reusable statements of the view manager point into the old library:
   * release them only now that the main loop is not pumped any more */
  dt_view_manager_clear_statements(darktable.view_manager);

  if(renaming)
  {
    moved_from = g_strdup(rename_from);
    dt_database_close_library((struct dt_database_t *)darktable.db);
    _apply_pending_rename();
  }
  g_free(rename_from);
  g_free(rename_to);

  dt_session_ensure_layout(canonical);
  gchar *db = _db_in_root(canonical);
  if(!db) db = _session_db_name(canonical);
  _session_progress(progress, _("opening session library"), 0.30);

  if(!dt_database_switch((struct dt_database_t *)darktable.db, db))
  {
    dt_print(DT_DEBUG_ALWAYS, "[session] cannot open the library of %s", canonical);
    dt_view_manager_init_statements(darktable.view_manager);
    g_free(db);
    g_free(canonical);
    g_free(moved_from);
    dt_start_backthumbs_crawler();
    _switching = FALSE;
    dt_control_progress_destroy(progress);
    _session_pump_events();
    return FALSE;
  }
  g_free(db);
  dt_view_manager_init_statements(darktable.view_manager);

  g_free(_active_root);
  _active_root = canonical;
  _session_progress(progress, _("opening session library"), 0.50);

  dt_session_after_open(darktable.db);
  _session_clear_filters();
  dt_upgrade_maker_model(darktable.db);

  /* every cache of the previous library is stale, even where imgids repeat */
  dt_image_cache_cleanup();
  dt_image_cache_init();
  dt_mipmap_cache_cleanup();
  dt_mipmap_cache_init();
  if(moved_from)
  {
    _remove_cache_only_root(moved_from);
    g_free(moved_from);
  }
  /* hand the memory of the dropped caches back to the system */
#ifdef __APPLE__
  malloc_zone_pressure_relief(NULL, 0);
#elif defined(__GLIBC__)
  malloc_trim(0);
#endif
  _session_progress(progress, _("loading session images"), 0.70);

  /* the images of the new collection are known to the crawler for sidecars
   * and to the thumbnail jobs without the gui showing them yet */
  dt_control_set_mouse_over_id(NO_IMGID);
  dt_collection_memory_update();
  _session_prefetch_thumbs();
  _session_progress(progress, _("loading session images"), 0.85);

  /* the new library may carry saved rows of its own selection; start empty */
  if(darktable.selection) dt_selection_clear(darktable.selection);

  /* ids remembered by the gui belong to the previous library */
  dt_control_set_mouse_over_id(NO_IMGID);
  if(darktable.gui) darktable.gui->expanded_group_id = NO_IMGID;

  dt_collection_update_query(darktable.collection, DT_COLLECTION_CHANGE_NEW_QUERY,
                             DT_COLLECTION_PROP_UNDEF, NULL);
  DT_CONTROL_SIGNAL_RAISE(DT_SIGNAL_FILMROLLS_CHANGED);
  if(darktable.lib)
    for(GList *l = darktable.lib->plugins; l; l = l->next)
    {
      dt_lib_module_t *module = l->data;
      if(module && module->widget) dt_lib_gui_queue_update(module);
    }
  /* the rules were cleared in the config; rebuild the rule widgets from it,
     otherwise the toolbar keeps showing the filter of the library left behind */
  if(darktable.view_manager->proxy.module_filtering.module)
    darktable.view_manager->proxy.module_filtering.update(
      darktable.view_manager->proxy.module_filtering.module);
  _session_progress(progress, _("loading session images"), 0.99);

  dt_control_queue_redraw_center();
  dt_start_backthumbs_crawler();
  /* a copy or in-place import waiting for this library starts now */
  dt_session_start_pending_import();
  _session_progress(progress, _("session ready"), 1.0);
  dt_control_progress_destroy(progress);
  _session_pump_events();
  _switching = FALSE;
  return TRUE;
}

typedef struct _session_switch_request_t
{
  gchar *root;
  guint tries;
} _session_switch_request_t;

static gboolean _session_switch_timeout(gpointer data)
{
  _session_switch_request_t *req = data;
  if(dt_session_switch(req->root))
  {
    g_free(req->root);
    g_free(req);
    return G_SOURCE_REMOVE;
  }
  if(req->tries == 4)
    dt_control_log(_("switching session as soon as background jobs and dialogs are done"));
  if(++req->tries >= 240)
  {
    dt_print(DT_DEBUG_ALWAYS, "[session] giving up switching to %s", req->root);
    dt_control_log(_("cannot switch session while the application is busy"));
    g_free(req->root);
    g_free(req);
    return G_SOURCE_REMOVE;
  }
  g_timeout_add(250, _session_switch_timeout, req);
  return G_SOURCE_REMOVE;
}

void dt_session_request_switch(const gchar *root)
{
  if(!root || !*root) return;
  _session_switch_request_t *req = g_malloc0(sizeof(*req));
  req->root = _canonical_root(root);
  g_timeout_add(30, _session_switch_timeout, req);
}

gboolean dt_session_route_import_inplace(GList *paths,
                                         const gchar *datetime_override)
{
  if(!paths) return FALSE;
  const gchar *first = (const gchar *)paths->data;
  if(!first) return FALSE;
  gchar *root = dt_session_root_for_path(first);
  if(!root) return FALSE;
  if(_active_root && !g_strcmp0(root, _active_root))
  {
    g_free(root);
    return FALSE;
  }
  dt_session_ensure_layout(root);

  _write_pending_import(datetime_override, "inplace", NULL, paths);

  dt_session_set_last(root);
  dt_session_request_switch(root);
  g_free(root);
  return TRUE;
}

gboolean dt_session_route_import_copy(GList *paths,
                                      const gchar *datetime_override,
                                      const gchar *root,
                                      const gchar *filmroll_dir)
{
  if(!paths || !root || !filmroll_dir) return FALSE;
  if(_active_root && !g_strcmp0(root, _active_root)) return FALSE;
  dt_session_ensure_layout(root);

  _write_pending_import(datetime_override, "copy", filmroll_dir, paths);

  dt_session_set_last(root);
  dt_session_request_switch(root);
  return TRUE;
}

gboolean dt_session_route_copy_import(GList *paths, const gchar *datetime_override)
{
  if(!paths || !dt_session_is_active()) return FALSE;
  /* where the import patterns would put the film roll for the first file */
  gchar *target = dt_import_session_probe_path((const gchar *)paths->data, datetime_override);
  gchar *probe = target ? g_build_filename(target, "x", NULL) : NULL;
  gchar *root = probe ? dt_session_root_for_path(probe) : NULL;
  g_free(probe);
  gboolean routed = FALSE;
  if(root && g_strcmp0(root, dt_session_active_root()))
    routed = dt_session_route_import_copy(paths, datetime_override, root, target);
  g_free(root);
  g_free(target);
  return routed;
}

gchar *dt_session_root_directory(void)
{
  if(!dt_session_is_active()) return NULL;
  gchar *root = dt_conf_get_path("session/root_directory");
  gchar *home = dt_loc_get_home_dir(NULL);
  /* the unset default is the home directory, which is no sessions root */
  const gboolean unset = !root || !*root || !g_strcmp0(root, home)
                         || !g_file_test(root, G_FILE_TEST_IS_DIR);
  g_free(home);
  if(unset) g_clear_pointer(&root, g_free);
  return root;
}

gchar *dt_session_tree_root(void)
{
  if(!dt_session_is_active()) return NULL;
  gchar *root = dt_session_root_directory();
  if(root) return root;
  return g_strdup(dt_session_active_root());
}

gchar *dt_session_capture_dir(void)
{
  if(!dt_session_is_active()) return NULL;
  return g_build_filename(dt_session_active_root(), "Capture", "RAW", NULL);
}

gchar *dt_session_root_for_folder(const gchar *folder, const gchar *limit)
{
  if(!folder || !*folder) return NULL;
  gchar *cur = _canonical_root(folder);
  gchar *stop = limit ? _canonical_root(limit) : NULL;
  if(stop)
  {
    const size_t n = strlen(stop);
    if(strncmp(cur, stop, n) || (cur[n] && cur[n] != G_DIR_SEPARATOR))
    {
      g_free(cur);
      g_free(stop);
      return NULL;
    }
  }
  gchar *result = NULL;
  while(cur)
  {
    gchar *db = _db_in_root(cur);
    if(db)
    {
      g_free(db);
      result = cur;
      break;
    }
    if(stop && !strcmp(cur, stop)) break;
    gchar *parent = g_path_get_dirname(cur);
    if(!strcmp(parent, cur))
    {
      g_free(parent);
      break;
    }
    g_free(cur);
    cur = parent;
  }
  g_free(stop);
  if(!result) g_free(cur);
  return result;
}

gchar *dt_session_rename(const gchar *root, const gchar *name, gboolean *pending,
                         GError **error)
{
  if(pending) *pending = FALSE;
  if(!root || !name || !*name || strchr(name, G_DIR_SEPARATOR) || !strcmp(name, ".")
     || !strcmp(name, ".."))
  {
    g_set_error(error, G_IO_ERROR, G_IO_ERROR_INVALID_ARGUMENT, "invalid session name");
    return NULL;
  }
  gchar *canonical = _canonical_root(root);
  if(!g_file_test(canonical, G_FILE_TEST_IS_DIR))
  {
    g_free(canonical);
    g_set_error(error, G_IO_ERROR, G_IO_ERROR_NOT_FOUND, "session folder not found");
    return NULL;
  }
  gchar *base = g_path_get_basename(canonical);
  const gboolean same = !strcmp(base, name);
  g_free(base);
  if(same) return canonical;

  gchar *parent = g_path_get_dirname(canonical);
  gchar *target = g_build_filename(parent, name, NULL);
  g_free(parent);
  if(g_file_test(target, G_FILE_TEST_EXISTS))
  {
    g_free(target);
    g_free(canonical);
    g_set_error(error, G_IO_ERROR, G_IO_ERROR_EXISTS, "a folder with this name already exists");
    return NULL;
  }

  if(_active_root && !strcmp(canonical, _active_root))
  {
    gchar *pending_file = _config_file("session-pending-rename");
    gchar *body = g_strdup_printf("%s\n%s\n", canonical, target);
    g_file_set_contents(pending_file, body, -1, NULL);
    g_free(body);
    g_free(pending_file);
    gchar *db = _db_in_root(canonical);
    gchar *id = db ? _read_session_id(db) : NULL;
    _write_last_file(target, id);
    g_free(id);
    g_free(db);
    if(pending) *pending = TRUE;
    g_free(canonical);
    return target;
  }

  if(g_rename(canonical, target) != 0)
  {
    g_set_error(error, G_IO_ERROR, G_IO_ERROR_FAILED, "cannot rename session folder: %s",
                g_strerror(errno));
    g_free(target);
    g_free(canonical);
    return NULL;
  }
  _rename_session_db(target);
  _rewrite_list(canonical, target);
  g_free(canonical);
  return target;
}

gchar *dt_session_move(const gchar *root, const gchar *destination, gboolean *pending,
                       GError **error)
{
  if(pending) *pending = FALSE;
  if(!root || !destination || !*destination)
  {
    g_set_error(error, G_IO_ERROR, G_IO_ERROR_INVALID_ARGUMENT, "invalid session destination");
    return NULL;
  }
  gchar *canonical = _canonical_root(root);
  if(!g_file_test(canonical, G_FILE_TEST_IS_DIR))
  {
    g_free(canonical);
    g_set_error(error, G_IO_ERROR, G_IO_ERROR_NOT_FOUND, "session folder not found");
    return NULL;
  }
  gchar *parent = _canonical_root(destination);
  if(!g_file_test(parent, G_FILE_TEST_IS_DIR))
  {
    g_free(canonical);
    g_free(parent);
    g_set_error(error, G_IO_ERROR, G_IO_ERROR_NOT_FOUND, "destination folder not found");
    return NULL;
  }
  const size_t n = strlen(canonical);
  if(!strcmp(parent, canonical)
     || (!strncmp(parent, canonical, n) && parent[n] == G_DIR_SEPARATOR))
  {
    g_free(canonical);
    g_free(parent);
    g_set_error(error, G_IO_ERROR, G_IO_ERROR_INVALID_ARGUMENT,
                "cannot move a session into itself");
    return NULL;
  }
  gchar *base = g_path_get_basename(canonical);
  gchar *target = g_build_filename(parent, base, NULL);
  g_free(base);
  g_free(parent);
  if(!strcmp(target, canonical))
  {
    g_free(target);
    return canonical;
  }
  if(g_file_test(target, G_FILE_TEST_EXISTS))
  {
    g_free(target);
    g_free(canonical);
    g_set_error(error, G_IO_ERROR, G_IO_ERROR_EXISTS, "a folder with this name already exists");
    return NULL;
  }

  if(_active_root && !strcmp(canonical, _active_root))
  {
    gchar *pending_file = _config_file("session-pending-rename");
    gchar *body = g_strdup_printf("%s\n%s\n", canonical, target);
    g_file_set_contents(pending_file, body, -1, NULL);
    g_free(body);
    g_free(pending_file);
    gchar *db = _db_in_root(canonical);
    gchar *id = db ? _read_session_id(db) : NULL;
    _write_last_file(target, id);
    g_free(id);
    g_free(db);
    if(pending) *pending = TRUE;
    g_free(canonical);
    return target;
  }

  if(g_rename(canonical, target) != 0)
  {
    g_set_error(error, G_IO_ERROR, G_IO_ERROR_FAILED, "cannot move session folder: %s",
                g_strerror(errno));
    g_free(target);
    g_free(canonical);
    return NULL;
  }
  _rename_session_db(target);
  _rewrite_list(canonical, target);
  g_free(canonical);
  return target;
}

void dt_session_forget(const gchar *root)
{
  if(!root || !*root) return;
  gchar *canonical = _canonical_root(root);
  gchar *list_path = _config_file("sessions.list");
  gchar *contents = NULL;
  if(!g_file_get_contents(list_path, &contents, NULL, NULL)) contents = g_strdup("");
  gchar **lines = g_strsplit(contents, "\n", -1);
  GString *out = g_string_new(NULL);
  for(gchar **l = lines; l && *l; l++)
  {
    if(!**l || !strcmp(*l, canonical)) continue;
    g_string_append_printf(out, "%s\n", *l);
  }
  g_strfreev(lines);
  g_free(contents);
  g_free(list_path);
  _write_list(out);
  g_string_free(out, TRUE);
  g_free(canonical);
}

/* does dir hold every sampled image file of a film roll? */
static gboolean _dir_holds_files(const gchar *dir, const GList *samples)
{
  if(!samples) return FALSE;
  for(const GList *l = samples; l; l = l->next)
  {
    gchar *path = g_build_filename(dir, (const gchar *)l->data, NULL);
    const gboolean ok = g_file_test(path, G_FILE_TEST_EXISTS);
    g_free(path);
    if(!ok) return FALSE;
  }
  return TRUE;
}

/* depth-first search below dir for a directory that is no film roll yet
 * and holds all the sampled files */
static gchar *_find_renamed_dir(const gchar *dir, GHashTable *known,
                                const GList *samples, int depth)
{
  if(depth > 10) return NULL;
  GDir *d = g_dir_open(dir, 0, NULL);
  if(!d) return NULL;
  gchar *found = NULL;
  const gchar *name;
  while((name = g_dir_read_name(d)) != NULL)
  {
    if(name[0] == '.') continue;
    gchar *child = g_build_filename(dir, name, NULL);
    if(!g_file_test(child, G_FILE_TEST_IS_DIR))
    {
      g_free(child);
      continue;
    }
    if(!g_hash_table_lookup(known, child) && _dir_holds_files(child, samples))
    {
      found = child;
      break;
    }
    found = _find_renamed_dir(child, known, samples, depth + 1);
    g_free(child);
    if(found) break;
  }
  g_dir_close(d);
  return found;
}

gboolean dt_session_sync_filmrolls(const gchar *root)
{
  sqlite3 *db = dt_database_get(darktable.db);
  if(!db || !root || !*root) return FALSE;

  GHashTable *known = g_hash_table_new_full(g_str_hash, g_str_equal, g_free, NULL);
  GHashTable *stale = g_hash_table_new_full(g_str_hash, g_str_equal, g_free, NULL);
  sqlite3_stmt *stmt = NULL;
  if(sqlite3_prepare_v2(db, "SELECT id, folder FROM main.film_rolls", -1, &stmt, NULL)
     == SQLITE_OK)
  {
    while(sqlite3_step(stmt) == SQLITE_ROW)
    {
      const int id = sqlite3_column_int(stmt, 0);
      const gchar *folder = (const gchar *)sqlite3_column_text(stmt, 1);
      if(!folder) continue;
      gchar *copy = g_strdup(folder);
      if(g_file_test(copy, G_FILE_TEST_IS_DIR))
        g_hash_table_insert(known, copy, GINT_TO_POINTER(id));
      else
        g_hash_table_insert(stale, copy, GINT_TO_POINTER(id));
    }
    sqlite3_finalize(stmt);
  }

  gboolean changed = FALSE;
  if(g_hash_table_size(stale))
  {
    GHashTableIter iter;
    gpointer key, value;
    g_hash_table_iter_init(&iter, stale);
    while(g_hash_table_iter_next(&iter, &key, &value))
    {
      const int id = GPOINTER_TO_INT(value);
      const gchar *folder = (const gchar *)key;

      GList *samples = NULL;
      if(sqlite3_prepare_v2(db, "SELECT filename FROM main.images WHERE film_id = ?1"
                                " ORDER BY id LIMIT 3", -1, &stmt, NULL) == SQLITE_OK)
      {
        sqlite3_bind_int(stmt, 1, id);
        while(sqlite3_step(stmt) == SQLITE_ROW)
          samples = g_list_append(samples, g_strdup((const gchar *)sqlite3_column_text(stmt, 0)));
        sqlite3_finalize(stmt);
      }
      if(!samples) continue;

      /* search below the nearest folder that still exists */
      gchar *ancestor = g_strdup(folder);
      while(ancestor && !g_file_test(ancestor, G_FILE_TEST_IS_DIR))
      {
        gchar *parent = g_path_get_dirname(ancestor);
        if(!strcmp(parent, ancestor))
        {
          g_free(parent);
          break;
        }
        g_free(ancestor);
        ancestor = parent;
      }
      if(ancestor && !strncmp(ancestor, root, strlen(root)))
      {
        gchar *found = _find_renamed_dir(ancestor, known, samples, 0);
        if(found)
        {
          dt_print(DT_DEBUG_ALWAYS, "[session] film roll %s moved to %s", folder, found);
          if(sqlite3_prepare_v2(db, "UPDATE main.film_rolls SET folder = ?1 WHERE id = ?2",
                                -1, &stmt, NULL) == SQLITE_OK)
          {
            sqlite3_bind_text(stmt, 1, found, -1, SQLITE_TRANSIENT);
            sqlite3_bind_int(stmt, 2, id);
            sqlite3_step(stmt);
            sqlite3_finalize(stmt);
            changed = TRUE;
          }
          g_hash_table_insert(known, found, GINT_TO_POINTER(id));
        }
      }
      g_free(ancestor);
      g_list_free_full(samples, g_free);
    }
  }

  g_hash_table_destroy(known);
  g_hash_table_destroy(stale);
  return changed;
}

static gboolean _pending_import_cb(gpointer data)
{
  gchar *pending = _config_file("session-pending-import");
  gchar *contents = NULL;
  if(!g_file_get_contents(pending, &contents, NULL, NULL))
  {
    g_free(pending);
    return G_SOURCE_REMOVE;
  }
  g_unlink(pending);
  g_free(pending);

  gchar **lines = g_strsplit(contents, "\n", -1);
  g_free(contents);
  const int n = g_strv_length(lines);
  const gchar *override = (n > 0 && lines[0][0]) ? lines[0] : NULL;
  const gchar *mode = n > 1 ? lines[1] : NULL;
  const gchar *filmroll_dir = (n > 2 && lines[2][0]) ? lines[2] : NULL;
  GList *paths = NULL;
  for(int i = 3; i < n; i++)
    if(lines[i][0]) paths = g_list_append(paths, g_strdup(lines[i]));
  if(paths)
  {
    if(!g_strcmp0(mode, "copy"))
      dt_control_import_to(paths, override, filmroll_dir);
    else
      dt_control_import(paths, override, TRUE);
  }
  g_strfreev(lines);
  return G_SOURCE_REMOVE;
}

void dt_session_start_pending_import(void)
{
  gchar *pending = _config_file("session-pending-import");
  const gboolean exists = g_file_test(pending, G_FILE_TEST_EXISTS);
  g_free(pending);
  if(exists)
    g_timeout_add(1500, _pending_import_cb, NULL);
}
