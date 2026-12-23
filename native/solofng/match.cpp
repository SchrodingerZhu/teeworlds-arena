#include "game.h"

#include <engine/storage.h>

static bool s_MatchOpen = false;

// One game without network, stepped by the caller.
struct ArenaMatch
{
	explicit ArenaMatch(const CServerSettings &Settings) : m_Access(Settings) { m_Access.StartOffline(); }
	~ArenaMatch() { m_Access.StopOffline(); }
	CArenaAccess m_Access;
};

int arena_state_size() { return sizeof(ArenaState); }

ArenaMatch *arena_match_create(const char *data_dir, const char *run_dir, const char *map, int num_players, uint64_t seed, int max_ticks)
{
	if(s_MatchOpen || num_players < 2 || num_players > ARENA_MAX_PLAYERS || !arena_map_load(data_dir, map))
		return nullptr;
	s_MatchOpen = true;
	return new ArenaMatch({data_dir, run_dir, map, num_players, seed, max_ticks});
}

void arena_match_destroy(ArenaMatch *match)
{
	delete match;
	s_MatchOpen = false;
}

void arena_match_step(ArenaMatch *match, const ArenaInput *inputs) { match->m_Access.StepOffline(inputs); }
void arena_match_state(ArenaMatch *match, ArenaState *state) { match->m_Access.ReadState(state); }
