// Names that all games share. arena/types.py mirrors the constants and ArenaInput.
#pragma once
#include <cstdint>

enum
{
	ARENA_WEAPON_NONE = 0,
	ARENA_WEAPON_HAMMER,
	ARENA_WEAPON_GUN,
	ARENA_WEAPON_SHOTGUN,
	ARENA_WEAPON_GRENADE,
	ARENA_WEAPON_LASER,
	ARENA_WEAPON_NINJA,
	ARENA_NUM_WEAPONS,

	ARENA_HOOK_IDLE = 0,
	ARENA_HOOK_FLYING,
	ARENA_HOOK_ATTACHED,
	ARENA_HOOK_RETRACTED,

	// A game can add tiles after these.
	ARENA_TILE_EMPTY = 0,
	ARENA_TILE_SOLID,
	ARENA_TILE_DEATH,
	ARENA_TILE_UNHOOKABLE,
};

struct ArenaInput
{
	int32_t direction, jump, hook, fire, weapon;
	float aim_x, aim_y;
};

struct ArenaMap;

extern "C" {
int arena_state_size();

// Maps are cached, live until the process ends and can be shared by threads.
ArenaMap *arena_map_load(const char *data_dir, const char *name);
void arena_map_size(ArenaMap *map, int32_t *width, int32_t *height);
void arena_map_tiles(ArenaMap *map, uint8_t *tiles);
float arena_map_distance(ArenaMap *map, float x0, float y0, float x1, float y1);
int arena_map_waypoint(ArenaMap *map, float x0, float y0, float x1, float y1, int steps, float *x, float *y);
int arena_map_line_of_sight(ArenaMap *map, float x0, float y0, float x1, float y1);
}
