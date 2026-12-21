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

G_BEGIN_DECLS

/** mirror the star level (0-5) and reject state into matching pixcake
 *  projects, keyed by the image filepath; a no-op unless
 *  misc/pixcake_sync_ratings is on */
void dt_pixcake_sync_rating(const dt_imgid_t imgid,
                            const int stars,
                            const gboolean rejected);

/** replay marks changed in pixcake into the darktable library: once on
 *  startup, then by polling the project dbs from the main loop (gui) */
void dt_pixcake_sync_start(void);

G_END_DECLS
