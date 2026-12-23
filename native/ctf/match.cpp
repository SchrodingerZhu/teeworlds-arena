#include "match.h"

#include <engine/config.h>
#include <engine/console.h>
#include <engine/map.h>
#include <engine/server.h>
#include <engine/shared/config.h>
#include <engine/shared/protocol.h>
#include <engine/storage.h>
#include <game/server/gamecontext.h>

// The part of the server that the game rules need, without clients or snapshots.
class COfflineServer : public IServer
{
public:
	COfflineServer()
	{
		m_CurrentGameTick = 0;
		m_TickSpeed = SERVER_TICK_SPEED;
	}
	void Advance() { m_CurrentGameTick++; }

	const char *ClientName(int) const override { return ""; }
	const char *ClientClan(int) const override { return ""; }
	int ClientCountry(int) const override { return -1; }
	bool ClientIngame(int) const override { return false; }
	int GetClientInfo(int, CClientInfo *) const override { return 0; }
	void GetClientAddr(int, char *pAddrStr, int) const override { pAddrStr[0] = 0; }
	int GetClientVersion(int) const override { return 0; }
	int SendMsg(CMsgPacker *, int, int) override { return 0; }
	void SetClientName(int, char const *) override {}
	void SetClientClan(int, char const *) override {}
	void SetClientCountry(int, int) override {}
	void SetClientScore(int, int) override {}
	int SnapNewID() override { return 0; }
	void SnapFreeID(int) override {}
	void *SnapNewItem(int, int, int) override { return 0; }
	void SnapSetStaticsize(int, int) override {}
	void SetRconCID(int) override {}
	bool IsAuthed(int) const override { return false; }
	bool IsBanned(int) override { return false; }
	void Kick(int, const char *) override {}
	void DemoRecorder_HandleAutoStart() override {}
	bool DemoRecorder_IsRecording() override { return false; }
};

ArenaMatch::ArenaMatch(ArenaMap *pMap, int TeamSize, uint64_t Seed, int MaxTicks) :
	m_RandomState(Seed),
	m_pKernel(IKernel::Create()),
	m_pServer(new COfflineServer),
	m_pStorage(CreateMemoryStorage(static_cast<CMapFile *>(pMap)->m_File)),
	m_pConfig(CreateConfigManager()),
	m_pConsole(CreateConsole(CFGFLAG_SERVER)),
	m_pEngineMap(CreateEngineMap()),
	m_pGameServer(CreateGameServer())
{
	m_pKernel->RegisterInterface(static_cast<IServer *>(m_pServer.get()));
	m_pKernel->RegisterInterface(m_pStorage.get());
	m_pKernel->RegisterInterface(m_pConfig.get());
	m_pKernel->RegisterInterface(m_pConsole.get());
	m_pKernel->RegisterInterface(static_cast<IEngineMap *>(m_pEngineMap.get()));
	m_pKernel->RegisterInterface(static_cast<IMap *>(m_pEngineMap.get()));
	m_pKernel->RegisterInterface(m_pGameServer.get());

	m_pConfig->Init(CFGFLAG_SERVER);
	m_pConsole->Init();
	CConfig *pValues = m_pConfig->Values();
	str_copy(pValues->m_SvGametype, "ctf", sizeof(pValues->m_SvGametype));
	pValues->m_SvScorelimit = 0;
	pValues->m_SvTimelimit = 0;
	pValues->m_SvPlayerSlots = TeamSize * 2;
	pValues->m_SvMaxClients = TeamSize * 2;
	pValues->m_SvTeambalanceTime = 0;

	uint64_t Saved = g_RandomState;
	g_RandomState = m_RandomState;
	dbg_assert(m_pEngineMap->Load(static_cast<CMapFile *>(pMap)->m_Name.c_str()), "cannot load map");
	m_pGameServer->OnInit();

	m_Access.m_pGame = static_cast<CGameContext *>(m_pGameServer.get());
	m_Access.m_TeamSize = TeamSize;
	m_Access.m_MaxTicks = MaxTicks;
	m_Access.ConnectPlayers();

	// The first ticks reset the world and place the players.
	for(int i = 0; i < SERVER_TICK_SPEED * 5 && !m_Access.AllAlive(); i++)
		Tick();
	m_Access.RestartClock();
	m_RandomState = g_RandomState;
	g_RandomState = Saved;
}

ArenaMatch::~ArenaMatch()
{
	m_pGameServer->OnShutdown();
	m_pEngineMap->Unload();
}

void ArenaMatch::Tick()
{
	m_pServer->Advance();
	m_pGameServer->OnTick();
	m_Access.m_pGame->m_Events.Clear();
}

void ArenaMatch::Step(const ArenaInput *pInputs)
{
	uint64_t Saved = g_RandomState;
	g_RandomState = m_RandomState;
	m_Access.ApplyInputs(pInputs);
	Tick();
	m_RandomState = g_RandomState;
	g_RandomState = Saved;
}

ArenaMatch *arena_match_create(ArenaMap *map, int team_size, uint64_t seed, int max_ticks)
{
	if(team_size < 1 || team_size * 2 > ARENA_MAX_PLAYERS)
		return nullptr;
	return new ArenaMatch(map, team_size, seed, max_ticks);
}

int arena_state_size() { return sizeof(ArenaState); }

void arena_match_destroy(ArenaMatch *match) { delete match; }
void arena_match_step(ArenaMatch *match, const ArenaInput *inputs) { match->Step(inputs); }
void arena_match_state(ArenaMatch *match, ArenaState *state) { match->m_Access.ReadState(state); }
