#include "game.h"

#include <engine/config.h>
#include <engine/console.h>
#include <engine/engine.h>
#include <engine/map.h>
#include <engine/masterserver.h>
#include <engine/server.h>
#include <engine/shared/config.h>
#include <engine/shared/demo.h>
#include <engine/shared/econ.h>
#include <engine/shared/mapchecker.h>
#include <engine/shared/netban.h>
#include <engine/shared/network.h>
#include <engine/shared/protocol.h>
#include <engine/shared/snapshot.h>
#include <engine/storage.h>
#include <game/server/gamecontext.h>
#include <game/server/player.h>

#include <engine/server/register.h>
#include <engine/server/server.h>

#include <memory>

namespace {

struct CLiveGame
{
	CArenaAccess m_Access;
	ArenaTickCallback m_pfnCallback;
	void *m_pUser;
	ArenaState m_State;
	ArenaInput m_aInputs[ARENA_MAX_PLAYERS];

	bool m_aWatching[MAX_CLIENTS];

	// New spectators follow a player at first. They can change the view in the client.
	void WelcomeSpectators()
	{
		CGameContext *pGame = m_Access.m_pGame;
		for(int i = 0; i < m_Access.m_FirstClientID; i++)
		{
			CPlayer *pPlayer = pGame->Server()->ClientIngame(i) ? pGame->m_apPlayers[i] : 0;
			if(pPlayer && !m_aWatching[i])
				pPlayer->SetSpectatorID(SPEC_PLAYER, m_Access.ClientID(0));
			m_aWatching[i] = pPlayer != 0;
		}
	}

	static bool BeforeTick(void *pUser)
	{
		CLiveGame *pThis = static_cast<CLiveGame *>(pUser);
		pThis->m_Access.ConnectPlayers(); // a map reload removes the bots
		pThis->WelcomeSpectators();
		pThis->m_Access.ReadState(&pThis->m_State);
		if(!pThis->m_pfnCallback(&pThis->m_State, pThis->m_aInputs, pThis->m_pUser))
			return false;
		if(!pThis->m_State.paused)
			pThis->m_Access.ApplyInputs(pThis->m_aInputs);
		return true;
	}
};

}

int arena_live_run(const char *data_dir, const char *run_dir, const char *map, int team_size, int port,
	int minutes, const char *const *names, const char *const *clans, int record, ArenaTickCallback before_tick, void *user)
{
	const int SPECTATOR_SLOTS = 16;
	if(team_size < 1 || team_size * 2 > ARENA_MAX_PLAYERS || secure_random_init() != 0)
		return -1;

	std::unique_ptr<IKernel> pKernel(IKernel::Create());
	std::unique_ptr<CServer> pServer(new CServer);
	std::unique_ptr<IEngine> pEngine(CreateEngine("Teeworlds_Server"));
	std::unique_ptr<IEngineMap> pEngineMap(CreateEngineMap());
	std::unique_ptr<IGameServer> pGameServer(CreateGameServer());
	std::unique_ptr<IConsole> pConsole(CreateConsole(CFGFLAG_SERVER | CFGFLAG_ECON));
	std::unique_ptr<IEngineMasterServer> pMasterServer(CreateEngineMasterServer());
	std::unique_ptr<IStorage> pStorage(CreateDataStorage(data_dir, run_dir));
	std::unique_ptr<IConfigManager> pConfig(CreateConfigManager());

	pServer->InitRegister(&pServer->m_NetServer, pMasterServer.get(), pConfig->Values(), pConsole.get());
	pKernel->RegisterInterface(static_cast<IServer *>(pServer.get()));
	pKernel->RegisterInterface(pEngine.get());
	pKernel->RegisterInterface(static_cast<IEngineMap *>(pEngineMap.get()));
	pKernel->RegisterInterface(static_cast<IMap *>(pEngineMap.get()));
	pKernel->RegisterInterface(pGameServer.get());
	pKernel->RegisterInterface(pConsole.get());
	pKernel->RegisterInterface(pStorage.get());
	pKernel->RegisterInterface(pConfig.get());
	pKernel->RegisterInterface(static_cast<IEngineMasterServer *>(pMasterServer.get()));
	pKernel->RegisterInterface(static_cast<IMasterServer *>(pMasterServer.get()));

	pEngine->Init();
	pConfig->Init(CFGFLAG_SERVER | CFGFLAG_ECON);
	pConsole->Init();
	pMasterServer->Init();
	pServer->InitInterfaces(pConfig->Values(), pConsole.get(), pGameServer.get(), pEngineMap.get(), pStorage.get());
	pServer->RegisterCommands();
	pConfig->RestoreStrings();

	CConfig *pValues = pConfig->Values();
	str_copy(pValues->m_SvName, "CTF arena", sizeof(pValues->m_SvName));
	str_copy(pValues->m_SvGametype, "ctf", sizeof(pValues->m_SvGametype));
	str_copy(pValues->m_SvMap, map, sizeof(pValues->m_SvMap));
	pValues->m_SvPort = port;
	pValues->m_SvRegister = 0;
	pValues->m_SvScorelimit = 0;
	pValues->m_SvTimelimit = minutes;
	pValues->m_SvMatchSwap = 0;
	pValues->m_SvTeambalanceTime = 0;
	pValues->m_SvInactiveKickTime = 0;
	pValues->m_SvPlayerSlots = team_size * 2;
	pValues->m_SvMaxClients = SPECTATOR_SLOTS;
	pValues->m_SvMaxClientsPerIP = SPECTATOR_SLOTS;
	pValues->m_SvHighBandwidth = 1;
	pValues->m_SvAutoDemoRecord = record;
	pServer->InitRconPasswordIfUnset();

	auto pLive = std::make_unique<CLiveGame>();
	pLive->m_Access.m_pGame = static_cast<CGameContext *>(pGameServer.get());
	pLive->m_Access.m_TeamSize = team_size;
	pLive->m_Access.m_FirstClientID = SPECTATOR_SLOTS;
	pLive->m_Access.m_MaxTicks = minutes * 60 * SERVER_TICK_SPEED;
	pLive->m_pfnCallback = before_tick;
	pLive->m_pUser = user;
	mem_zero(pLive->m_aInputs, sizeof(pLive->m_aInputs));
	mem_zero(pLive->m_aWatching, sizeof(pLive->m_aWatching));
	for(int i = 0; i < team_size * 2; i++)
	{
		int ID = pLive->m_Access.ClientID(i);
		str_copy(pServer->m_aaBotNames[ID], names[i], sizeof(pServer->m_aaBotNames[ID]));
		str_copy(pServer->m_aaBotClans[ID], clans[i], sizeof(pServer->m_aaBotClans[ID]));
	}
	pServer->m_pfnBeforeTick = CLiveGame::BeforeTick;
	pServer->m_pBeforeTickUser = pLive.get();
	return pServer->Run();
}
