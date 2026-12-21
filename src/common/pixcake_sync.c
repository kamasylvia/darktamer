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

/* pixcake stores per-project marks in a sqlite database under its user
 * directory (project_<id>/project.db), in thumbnail.starLevel and
 * thumbnail.selectFlag, keyed by the original filepath. it reads
 * ratings only from xmp packets of files its adobe xmp toolkit
 * accepts, which excludes camera raw extensions outright, so a
 * metadata sidecar cannot carry the rating; the only workable channel
 * is updating its database directly.
 *
 * selectFlag: 1 = select, -1 = exclude (pixcake's own no-flag value is
 * 0). a rejected image syncs as 0 stars + exclude; leaving the reject
 * state clears an exclude flag set earlier, but leaves a manual
 * select (1) alone.
 *
 * both directions: a rating change in darktable writes pixcake's db;
 * a poll of the project dbs (main loop timer) replays marks changed
 * in pixcake back into the darktable library.
 */

#include "common/darktable.h"
#include "common/file_location.h"
#include "common/image.h"
#include "common/pixcake_sync.h"
#include "common/ratings.h"
#include "control/conf.h"
#include "views/view.h"

#include <sqlite3.h>
#include <stdlib.h>
#include <sys/stat.h>
#include <time.h>

#define _PIXCAKE_REJECT_UPDATE \
  "UPDATE thumbnail SET starLevel = 0, selectFlag = -1 WHERE originalImagePath = ?1"

#define _PIXCAKE_STARLEVEL_UPDATE \
  "UPDATE thumbnail SET starLevel = ?1," \
  " selectFlag = CASE WHEN selectFlag = -1 THEN 0 ELSE selectFlag END" \
  " WHERE originalImagePath = ?2"

#define _PIXCAKE_POLL_MS 1500
/* the first pull must run from the main loop after the gui is set up:
 * rating signals raised while dt_gui_gtk_init is still running reach
 * the collection caches before they are ready and crash */
#define _PIXCAKE_STARTUP_MS 1000

/* set while replaying pixcake into darktable, so the write hook does
 * not echo the change straight back */
static gboolean _pulling = FALSE;
static GHashTable *_db_sigs = NULL;

/* ------------------------------------------------------------------ */
/* darktable -> pixcake                                               */
/* ------------------------------------------------------------------ */

static void _pixcake_sync_project(const gchar *project_db,
                                  const gchar *filepath,
                                  const gchar *real_filepath,
                                  const int starlevel,
                                  const gboolean rejected)
{
  sqlite3 *db = NULL;
  sqlite3_stmt *stmt = NULL;

  if(sqlite3_open_v2(project_db, &db,
                     SQLITE_OPEN_READWRITE, NULL) != SQLITE_OK)
  {
    if(db) sqlite3_close(db);
    return;
  }
  sqlite3_busy_timeout(db, 200);

  const gchar *paths[2] = { filepath, real_filepath };
  if(sqlite3_prepare_v2(db, rejected ? _PIXCAKE_REJECT_UPDATE
                                     : _PIXCAKE_STARLEVEL_UPDATE,
                        -1, &stmt, NULL) == SQLITE_OK)
  {
    for(int i = 0; i < 2; i++)
    {
      if(!paths[i]) continue;
      /* filepath given by darktable lacks resolved symlinks; pixcake
         stores the path it got at import, which may have them resolved */
      if(!rejected)
        sqlite3_bind_int(stmt, 1, starlevel);
      sqlite3_bind_text(stmt, rejected ? 1 : 2, paths[i], -1,
                        SQLITE_TRANSIENT);
      sqlite3_step(stmt);
      sqlite3_reset(stmt);
    }
    sqlite3_finalize(stmt);
  }
  sqlite3_close(db);
}

static void _pixcake_sync_user_db(const gchar *user_dir,
                                  const gchar *filepath,
                                  const gchar *real_filepath,
                                  const int starlevel,
                                  const gboolean rejected)
{
  /* thumbnails of deleted folders stay behind; a missing project
     directory is simply skipped below */
  GDir *dir = g_dir_open(user_dir, 0, NULL);
  if(dir)
  {
    const gchar *name;
    while((name = g_dir_read_name(dir)) != NULL)
    {
      if(!g_str_has_prefix(name, "project_")) continue;
      gchar *db = g_build_filename(user_dir, name, "project.db", NULL);
      if(g_file_test(db, G_FILE_TEST_EXISTS))
        _pixcake_sync_project(db, filepath, real_filepath, starlevel,
                              rejected);
      g_free(db);
    }
    g_dir_close(dir);
  }
}

void dt_pixcake_sync_rating(const dt_imgid_t imgid,
                            const int stars,
                            const gboolean rejected)
{
#if defined(__APPLE__)
  if(!dt_conf_get_bool("misc/pixcake_sync_ratings") || _pulling) return;

  /* pixcake keys thumbnails by the filepath as imported, i.e. the
     film roll path; the library local copy is a fallback */
  gchar *filepath = g_malloc0(4096);
  dt_image_full_path(imgid, filepath, 4096, NULL);
  if(filepath[0] == '\0')
  {
    g_free(filepath);
    return;
  }

  gchar *localcopy = g_malloc0(4096);
  gboolean from_cache = TRUE;
  dt_image_full_path(imgid, localcopy, 4096, &from_cache);
  if(!from_cache || g_strcmp0(localcopy, filepath) == 0)
  {
    g_free(localcopy);
    localcopy = NULL;
  }

  /* pixcake stores the path as imported, typically symlink-resolved */
  gchar *real_filepath = realpath(filepath, NULL);

  gchar *home = dt_loc_get_home_dir(NULL);
  gchar *base = g_build_filename(home, "Library/Application Support",
                                  "PixCake-qt_pro/db", NULL);
  GDir *dir = g_dir_open(base, 0, NULL);

  if(dir)
  {
    const gchar *name;
    while((name = g_dir_read_name(dir)) != NULL)
    {
      if(!g_str_has_prefix(name, "user_")) continue;
      gchar *user_dir = g_build_filename(base, name, NULL);
      _pixcake_sync_user_db(user_dir, filepath, real_filepath, stars,
                            rejected);
      if(localcopy)
      {
        gchar *real_localcopy = realpath(localcopy, NULL);
        _pixcake_sync_user_db(user_dir, localcopy, real_localcopy, stars,
                              rejected);
        free(real_localcopy);
      }
      g_free(user_dir);
    }
    g_dir_close(dir);
  }

  g_free(base);
  g_free(home);
  free(real_filepath);
  g_free(localcopy);
  g_free(filepath);
#endif
}

/* ------------------------------------------------------------------ */
/* pixcake -> darktable                                               */
/* ------------------------------------------------------------------ */

static gchar *_db_sig(const gchar *path)
{
  struct stat st;
  guint64 mtime, size;
  gchar *wal = g_strconcat(path, "-wal", NULL);
  struct stat wst;
  const gboolean has_wal = (stat(wal, &wst) == 0);
  g_free(wal);
  if(stat(path, &st) != 0) return NULL;
  mtime = (guint64)st.st_mtime;
  size = (guint64)st.st_size;
  if(has_wal)
  {
    mtime ^= (guint64)wst.st_mtime * G_GUINT64_CONSTANT(2654435761);
    size ^= (guint64)wst.st_size * G_GUINT64_CONSTANT(40503);
  }
  return g_strdup_printf("%" G_GUINT64_FORMAT ":%" G_GUINT64_FORMAT,
                         mtime, size);
}

static void _pixcake_pull_project(const gchar *project_db)
{
  sqlite3 *db = NULL;
  sqlite3_stmt *stmt = NULL;

  if(sqlite3_open_v2(project_db, &db, SQLITE_OPEN_READONLY, NULL)
     != SQLITE_OK)
  {
    if(db) sqlite3_close(db);
    return;
  }
  sqlite3_busy_timeout(db, 200);

  if(sqlite3_prepare_v2(db,
                        "SELECT originalImagePath, starLevel, selectFlag"
                        " FROM thumbnail", -1, &stmt, NULL) == SQLITE_OK)
  {
    while(sqlite3_step(stmt) == SQLITE_ROW)
    {
      const gchar *path = (const gchar *)sqlite3_column_text(stmt, 0);
      if(!path) continue;
      const int star = CLAMP(sqlite3_column_int(stmt, 1), 0, 5);
      const gboolean rejected = sqlite3_column_int(stmt, 2) < 0;

      dt_imgid_t imgid = dt_image_get_id_full_path(path);
      if(!dt_is_valid_imgid(imgid))
      {
        /* the same file spelled through a symlink */
        gchar *real = realpath(path, NULL);
        if(real)
        {
          imgid = dt_image_get_id_full_path(real);
          free(real);
        }
        if(!dt_is_valid_imgid(imgid)) continue;
      }

      const int target = rejected ? DT_VIEW_REJECT : star;
      if(dt_ratings_get(imgid) == target) continue;

      _pulling = TRUE;
      GList *list = g_list_append(NULL, GINT_TO_POINTER(imgid));
      dt_ratings_apply_on_list(list, target, FALSE);
      g_list_free(list);
      dt_image_write_sidecar_file(imgid);
      _pulling = FALSE;
    }
    sqlite3_finalize(stmt);
  }
  sqlite3_close(db);
}

static gboolean _pixcake_poll(gpointer data)
{
  if(!dt_conf_get_bool("misc/pixcake_sync_ratings")) return G_SOURCE_CONTINUE;

  gchar *home = dt_loc_get_home_dir(NULL);
  gchar *base = g_build_filename(home, "Library/Application Support",
                                  "PixCake-qt_pro/db", NULL);
  GDir *dir = g_dir_open(base, 0, NULL);

  if(dir)
  {
    const gchar *uname;
    while((uname = g_dir_read_name(dir)) != NULL)
    {
      if(!g_str_has_prefix(uname, "user_")) continue;
      gchar *user_dir = g_build_filename(base, uname, NULL);
      GDir *pdir = g_dir_open(user_dir, 0, NULL);
      if(pdir)
      {
        const gchar *pname;
        while((pname = g_dir_read_name(pdir)) != NULL)
        {
          if(!g_str_has_prefix(pname, "project_")) continue;
          gchar *db = g_build_filename(user_dir, pname, "project.db", NULL);
          if(g_file_test(db, G_FILE_TEST_EXISTS))
          {
            gchar *sig = _db_sig(db);
            if(sig && g_strcmp0(g_hash_table_lookup(_db_sigs, db), sig))
            {
              _pixcake_pull_project(db);
              g_hash_table_replace(_db_sigs, g_strdup(db), sig);
              sig = NULL;
            }
            g_free(sig);
          }
          g_free(db);
        }
        g_dir_close(pdir);
      }
      g_free(user_dir);
    }
    g_dir_close(dir);
  }

  g_free(base);
  g_free(home);
  return G_SOURCE_CONTINUE;
}

static gboolean _pixcake_startup_cb(gpointer data)
{
  _pixcake_poll(NULL);
  g_timeout_add(_PIXCAKE_POLL_MS, _pixcake_poll, NULL);
  return G_SOURCE_REMOVE;
}

void dt_pixcake_sync_start(void)
{
#if defined(__APPLE__)
  if(_db_sigs) return;
  _db_sigs = g_hash_table_new_full(g_str_hash, g_str_equal, g_free, g_free);
  g_timeout_add(_PIXCAKE_STARTUP_MS, _pixcake_startup_cb, NULL);
#endif
}
