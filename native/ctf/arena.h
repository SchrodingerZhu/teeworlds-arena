// C interface of the capture-the-flag library. arena/ctf/types.py mirrors the structures.
#pragma once
#include "../common/common.h"

enum
{
	ARENA_MAX_PLAYERS = 16,
	ARENA_MAX_PICKUPS = 128,
	ARENA_MAX_PROJECTILES = 128,

	ARENA_RED = 0,
	ARENA_BLUE = 1,

	ARENA_FLAG_AT_STAND = 0,
	ARENA_FLAG_CARRIED,
	ARENA_FLAG_DROPPED,
};

struct ArenaPlayer
{
	int32_t id, team, alive;
	float x, y, vx, vy;
	float aim_x, aim_y;
	int32_t health, armor, weapon;
	int32_t has_weapon[ARENA_NUM_WEAPONS];
	int32_t ammo[ARENA_NUM_WEAPONS];
	int32_t reload_ticks;
	int32_t grounded, air_jump_used;
	int32_t hook_state;
	float hook_x, hook_y;
	int32_t hooked_player;
	int32_t score;
	int32_t kills, deaths, damage_dealt, damage_taken;
	int32_t flag_grabs, flag_returns, flag_captures;
};

struct ArenaFlag
{
	float x, y;
	float stand_x, stand_y;
	int32_t status, carrier, return_ticks;
};

struct ArenaPickup
{
	float x, y;
	int32_t type, available, respawn_ticks;
};

struct ArenaProjectile
{
	float x, y, vx, vy;
	int32_t weapon, team;
};

struct ArenaState
{
	int32_t tick, ticks_left, paused;
	int32_t score[2];
	int32_t num_players, num_pickups, num_projectiles;
	ArenaPlayer players[ARENA_MAX_PLAYERS];
	ArenaFlag flags[2];
	ArenaPickup pickups[ARENA_MAX_PICKUPS];
	ArenaProjectile projectiles[ARENA_MAX_PROJECTILES];
};

struct ArenaMatch;
struct ArenaVector;

extern "C" {
ArenaMatch *arena_match_create(ArenaMap *map, int team_size, uint64_t seed, int max_ticks);
void arena_match_destroy(ArenaMatch *match);
void arena_match_step(ArenaMatch *match, const ArenaInput *inputs);
void arena_match_state(ArenaMatch *match, ArenaState *state);

// Runs a network server until `before_tick` returns 0. The callback receives
// the state before every tick and writes one input per player.
typedef int (*ArenaTickCallback)(const ArenaState *state, ArenaInput *inputs, void *user);
int arena_live_run(const char *data_dir, const char *run_dir, const char *map, int team_size, int port,
	int minutes, const char *const *names, const char *const *clans, int record, ArenaTickCallback before_tick, void *user);

// Observation and action coding of the learned policy.
int arena_policy_observation_size();
int arena_policy_num_heads();
int arena_policy_team_view_size();
void arena_policy_head_sizes(int32_t *sizes);
void arena_policy_observe(ArenaMap *map, const ArenaState *state, int player, float *out);
// The full game as one team sees it, for the value network in training. `player` comes first.
void arena_policy_team_view(ArenaMap *map, const ArenaState *state, int player, float *out);
void arena_policy_decode(ArenaMap *map, const ArenaState *state, int player, const int32_t *action, ArenaInput *input);

// Batches of matches for training. Arrays are ordered [match][player].
int arena_vector_num_signals();
ArenaVector *arena_vector_create(ArenaMap *const *maps, int num_maps, int num_matches, int team_size,
	int num_threads, uint64_t seed, int max_ticks, int frame_skip, float scatter_probability);
void arena_vector_destroy(ArenaVector *vector);
void arena_vector_observe(ArenaVector *vector, float *observations, float *team_views, uint8_t *alive);
void arena_vector_step(ArenaVector *vector, const int32_t *actions, float *observations, float *team_views, uint8_t *alive,
	float *signals, uint8_t *done);
}
