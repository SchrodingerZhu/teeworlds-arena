// C interface of the solofng library. arena/solofng/types.py mirrors the structures.
#pragma once
#include "../common/common.h"

enum
{
	ARENA_MAX_PLAYERS = 16,

	ARENA_TILE_SPIKE = ARENA_TILE_UNHOOKABLE + 1,
	ARENA_TILE_GOLD_SPIKE,
	ARENA_TILE_GREEN_SPIKE,
	ARENA_TILE_PURPLE_SPIKE,
	ARENA_TILE_TEAM_SPIKE,
};

struct ArenaPlayer
{
	int32_t id, alive;
	float x, y, vx, vy;
	float aim_x, aim_y;
	int32_t frozen_ticks;
	int32_t last_touched_by;
	int32_t weapon;
	int32_t reload_ticks[ARENA_NUM_WEAPONS];
	int32_t grounded, air_jump_used;
	int32_t hook_state;
	float hook_x, hook_y;
	int32_t hooked_player;
	int32_t score, kills, deaths;
};

struct ArenaState
{
	int32_t tick, ticks_left, paused;
	int32_t num_players;
	ArenaPlayer players[ARENA_MAX_PLAYERS];
};

struct ArenaMatch;

extern "C" {
// Returns null when the arguments are wrong or another match is open: the
// server keeps global data, so a process can have one match at a time.
ArenaMatch *arena_match_create(const char *data_dir, const char *run_dir, const char *map, int num_players, uint64_t seed, int max_ticks);
void arena_match_destroy(ArenaMatch *match);
void arena_match_step(ArenaMatch *match, const ArenaInput *inputs);
void arena_match_state(ArenaMatch *match, ArenaState *state);

// Runs a network server until `before_tick` returns 0. The callback receives
// the state before every tick and writes one input per player.
typedef int (*ArenaTickCallback)(const ArenaState *state, ArenaInput *inputs, void *user);
int arena_live_run(const char *data_dir, const char *run_dir, const char *map, int num_players, uint64_t seed, int port,
	int minutes, const char *const *names, const char *const *clans, int record, ArenaTickCallback before_tick, void *user);
}
