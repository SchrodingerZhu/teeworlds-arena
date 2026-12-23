#include "game.h"

#include <engine/server/server.h>
#include <engine/shared/config.h>

namespace {

struct CLiveGame
{
	CArenaAccess m_Access;
	ArenaTickCallback m_pfnCallback;
	void *m_pUser;
	ArenaState m_State;
	ArenaInput m_aInputs[ARENA_MAX_PLAYERS];

	static bool BeforeTick(void *pUser)
	{
		CLiveGame *pThis = static_cast<CLiveGame *>(pUser);
		pThis->m_Access.ConnectPlayers();
		pThis->m_Access.WelcomeSpectators();
		pThis->m_Access.ReadState(&pThis->m_State);
		if(!pThis->m_pfnCallback(&pThis->m_State, pThis->m_aInputs, pThis->m_pUser))
			return false;
		pThis->m_Access.ApplyInputs(pThis->m_aInputs);
		return true;
	}
};

}

int arena_live_run(const char *data_dir, const char *run_dir, const char *map, int num_players, uint64_t seed, int port,
	int minutes, const char *const *names, const char *const *clans, int record, ArenaTickCallback before_tick, void *user)
{
	const int SPECTATOR_SLOTS = 16;
	if(num_players < 2 || num_players > ARENA_MAX_PLAYERS || !arena_map_load(data_dir, map))
		return -1;

	CLiveGame Live{
		CArenaAccess({data_dir, run_dir, map, num_players, seed, minutes * 60 * SERVER_TICK_SPEED}),
		before_tick, user, {}, {}};
	Live.m_Access.m_ppNames = names;
	Live.m_Access.m_ppClans = clans;

	str_copy(g_Config.m_SvName, "solofng arena");
	g_Config.m_SvPort = port;
	g_Config.m_SvTimelimit = minutes;
	// The agents take all places in the game, so everybody else watches.
	g_Config.m_SvMaxClients = num_players + SPECTATOR_SLOTS;
	g_Config.m_SvSpectatorSlots = SPECTATOR_SLOTS;
	g_Config.m_SvMaxClientsPerIp = SPECTATOR_SLOTS;
	g_Config.m_SvAllowZoom = 1;
	g_Config.m_SvAutoDemoRecord = record;

	CServer *pServer = Live.m_Access.m_pServer;
	pServer->m_pfnBeforeTick = CLiveGame::BeforeTick;
	pServer->m_pBeforeTickUser = &Live;
	return pServer->Run();
}
