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

#pragma once

#include "common/darktable.h"
#include "common/database.h"

#include <glib.h>

G_BEGIN_DECLS

/* resolve the session database to open before dt_database_init(): from
 * --session DIR, else the last session, relocating a renamed session by
 * its session id. returns FALSE when no session is active. */
gboolean dt_session_resolve_startup(const gchar *configdir,
                                    const gchar *cli_root,
                                    gchar **db_path);

/* record the opened session database and rebase film roll paths when the
 * session folder was renamed or moved */
void dt_session_after_open(const struct dt_database_t *db);

gboolean dt_session_is_active(void);
const gchar *dt_session_active_root(void);

/* is this the file name of a session database (.photodb, or the older
 * .darktamerdb)? */
gboolean dt_session_is_db_path(const gchar *path);

/* canonical session root for a session database file path, or NULL */
gchar *dt_session_root_for_db(const gchar *db_path);

/* where the thumbnails of that session are cached: the mipmap cache
 * base path "<project>/.cache/mipmaps", or NULL */
gchar *dt_session_db_cache_dir(const gchar *db_path);

/* the first session database in root, or NULL when root holds none */
gchar *dt_session_db_path(const gchar *root);

/* find the session root owning an image path, or NULL */
gchar *dt_session_root_for_path(const gchar *path);

/* create the four default subdirectories (Capture, Selects, Output, Trash)
 * under root, creating root when missing */
gboolean dt_session_ensure_layout(const gchar *root);

/* make root the session opened on next start; shows it in the session list */
gboolean dt_session_set_last(const gchar *root);
void dt_session_clear_last(void);

/* roots registered under configdir, existing ones only, most recently
 * opened first */
GList *dt_session_list(void);

/* the sessions root directory chosen in the preferences, when it is an
 * existing directory other than the unset default; NULL otherwise */
gchar *dt_session_root_directory(void);

/* the directory the "folder" collection is rooted at: the configured root
 * directory, else the folder of the active session (NULL without session) */
gchar *dt_session_tree_root(void);

/* <session>/Capture/RAW, where imports into the active session put their
 * files; NULL without an active session */
gchar *dt_session_capture_dir(void);

/* the session root owning a folder: the folder itself or its nearest
 * ancestor holding a session database, or NULL. only searches below limit */
gchar *dt_session_root_for_folder(const gchar *folder, const gchar *limit);

/* rename a session folder and its database to "<parent>/<name>" and update
 * the session list. the open session cannot be renamed under its running
 * database: the rename is recorded and pending is set TRUE; the switch
 * requested with dt_session_request_switch(target) then closes the library,
 * moves the folder and file and opens the library there again.
 * returns the new root, or NULL with error set */
gchar *dt_session_rename(const gchar *root, const gchar *name, gboolean *pending,
                         GError **error);

/* move a session folder to "<destination>/<basename>" and update the session
 * list. destination must be an existing folder. the open session is moved
 * after its database closes: the move is recorded and pending is set TRUE,
 * then dt_session_request_switch(target) closes the library, moves the folder
 * and opens it again. returns the new root, or NULL with error set */
gchar *dt_session_move(const gchar *root, const gchar *destination, gboolean *pending,
                       GError **error);

/* remove root from the remembered session list; used after a session folder
 * is deleted from disk */
void dt_session_forget(const gchar *root);

/* film rolls below root whose folder vanished from disk, repointed to a
 * renamed directory that holds their files. returns TRUE when the database
 * changed */
gboolean dt_session_sync_filmrolls(const gchar *root);

/* copy import into another session: remember the files and the film roll
 * folder to copy them to, ask for the switch to that session and return
 * TRUE so the import job starts there instead of here */
gboolean dt_session_route_import_copy(GList *paths, const gchar *datetime_override,
                                      const gchar *root, const gchar *filmroll_dir);

/* a copy import would create a film roll of its own below the sessions
 * root: when that film roll is no film roll of the open session, ask for
 * the switch to the session it belongs to and return TRUE, so the files
 * are copied there instead of into the open session */
gboolean dt_session_route_copy_import(GList *paths, const gchar *datetime_override);

/* in-place import into another session: remember the files, ask for the
 * switch to that session and return TRUE so they are imported there */
gboolean dt_session_route_import_inplace(GList *paths,
                                         const gchar *datetime_override);

/* schedule a remembered import from the previous process, called once the
 * gui main loop is about to run */
void dt_session_start_pending_import(void);

/* switch the open library to the session at root without restarting the
 * process: closes the open library, opens the session's one and resets the
 * caches, selection and collection that belonged to the previous library.
 * only valid with the gui running; returns FALSE (leaving everything as it
 * was) while background jobs run or a dialog is open */
gboolean dt_session_switch(const gchar *root);

/* ask for the switch from gui code: tries from the main loop until the
 * application is idle */
void dt_session_request_switch(const gchar *root);

G_END_DECLS
