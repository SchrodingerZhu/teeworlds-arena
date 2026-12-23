#include "game.h"

#include <base/logger.h>
#include <base/str.h>

#include <engine/antibot.h>
#include <engine/config.h>
#include <engine/console.h>
#include <engine/engine.h>
#include <engine/http.h>
#include <engine/kernel.h>
#include <engine/server/antibot.h>
#include <engine/server/databases/connection_pool.h>
#include <engine/server/server.h>
#include <engine/shared/config.h>
#include <engine/storage.h>

#include <game/server/entities/character.h>
#include <game/server/gamecontext.h>
#include <game/server/gamecontroller.h>
#include <game/server/player.h>
#include <game/version.h>

#include <algorithm>
#include <cmath>
#include <mutex>
#include <numeric>
#include <random>
#include <string>

// The arena stops the server through its callback.
bool IsInterrupted() { return false; }

static const char *const SKINS[] = {
	"bluekitty", "redstripe", "limekitty", "pinky", "brownbear", "twintri", "toptri", "saddo",
	"coala", "warpaint", "bluestripe", "redbopp", "cammo", "twinbop", "cammostripes", "default"};

static void ShowOnlyWarnings()
{
	static std::once_flag s_Once;
	std::call_once(s_Once, [] {
		std::unique_ptr<ILogger> pLogger = log_logger_stdout();
		pLogger->SetFilter(CLogFilter{LEVEL_WARN});
		log_set_global_logger(pLogger.release());
	});
}

CArenaAccess::CArenaAccess(const CServerSettings &Settings) :
	m_Settings(Settings),
	m_pKernel(IKernel::Create()),
	m_Random(Settings.m_Seed),
	m_vSlots(Settings.m_NumPlayers)
{
	// The server moves the players in a fixed order, which gives some of them
	// an advantage. With random slots, it does not depend on the player index.
	std::iota(m_vSlots.begin(), m_vSlots.end(), 0);
	m_vInputOrder = m_vSlots;
	std::shuffle(m_vSlots.begin(), m_vSlots.end(), m_Random);
	ShowOnlyWarnings();
	srand(Settings.m_Seed);

	m_pServer = CreateServer();
	m_pKernel->RegisterInterface(m_pServer);
	IEngine *pEngine = CreateEngine(GAME_NAME, std::make_shared<CFutureLogger>());
	m_pKernel->RegisterInterface(pEngine);
	// The storage looks for the data folder beside this path.
	std::string DataDir = Settings.m_pDataDir;
	const char *pProgram = DataDir.c_str();
	m_pKernel->RegisterInterface(CreateTempStorage(Settings.m_pRunDir, 1, &pProgram).release());
	IConsole *pConsole = CreateConsole(CFGFLAG_SERVER | CFGFLAG_ECON).release();
	m_pKernel->RegisterInterface(pConsole);
	IConfigManager *pConfigManager = CreateConfigManager();
	m_pKernel->RegisterInterface(pConfigManager);
	IEngineHttp *pHttp = CreateEngineHttp();
	m_pKernel->RegisterInterface(pHttp);
	m_pKernel->RegisterInterface(static_cast<IHttp *>(pHttp), false);
	IEngineAntibot *pAntibot = CreateEngineAntibot();
	m_pKernel->RegisterInterface(pAntibot);
	m_pKernel->RegisterInterface(static_cast<IAntibot *>(pAntibot), false);
	IGameServer *pGameServer = CreateGameServer();
	m_pKernel->RegisterInterface(pGameServer);
	m_pGame = static_cast<CGameContext *>(pGameServer);

	pEngine->Init();
	pConsole->Init();
	pConfigManager->Init();
	m_pServer->RegisterCommands();

	str_copy(g_Config.m_SvGametype, "solofng");
	str_copy(g_Config.m_SvMap, Settings.m_pMap);
	str_copy(g_Config.m_SvRegister, "0");
	g_Config.m_SvSqliteFile[0] = '\0';
	g_Config.m_SvAnnouncementFilename[0] = '\0';
	// The ddnet-insta documentation recommends these two for fng.
	g_Config.m_SvFngHammer = 1;
	g_Config.m_SvPerWeaponReload = 1;
	g_Config.m_SvScorelimit = 0;
	g_Config.m_DbgDummies = Settings.m_NumPlayers;
}

CArenaAccess::~CArenaAccess() = default;

void CArenaAccess::StopOffline()
{
	m_pGame->OnShutdown(nullptr);
	m_pServer->DbPool()->OnShutdown();
}

void CArenaAccess::StartOffline()
{
	m_pServer->m_RunServer = CServer::RUNNING;
	m_pServer->m_AuthManager.Init();
	// The server frees this memory at the end.
	for(auto &Client : m_pServer->m_aClients)
		Client.m_pPersistentData = calloc(1, m_pGame->PersistentClientDataSize());
	m_pServer->m_pPersistentData = calloc(1, m_pGame->PersistentDataSize());
	m_pServer->LoadMap(m_Settings.m_pMap);
	m_pServer->Antibot()->Init();
	m_pGame->OnInit(nullptr);

	std::vector<ArenaInput> vIdle(m_Settings.m_NumPlayers, ArenaInput{});
	auto AllAlive = [this] {
		for(int i = 0; i < m_Settings.m_NumPlayers; i++)
			if(!m_pGame->GetPlayerChar(ClientId(i)))
				return false;
		return true;
	};
	do
		StepOffline(vIdle.data());
	while(!AllAlive());
	m_pGame->m_pController->m_GameStartTick = m_pServer->Tick();
}

void CArenaAccess::StepOffline(const ArenaInput *pInputs)
{
	m_pServer->UpdateDebugDummies(false);
	ConnectPlayers();
	ApplyInputs(pInputs);
	m_pServer->m_CurrentGameTick++;
	for(int i = 0; i < m_Settings.m_NumPlayers; i++)
		m_pGame->OnClientPredictedInput(ClientId(i), m_pServer->m_aClients[ClientId(i)].m_LatestInput.m_aData);
	m_pGame->OnTick();
	m_pGame->OnPostGlobalSnap(); // drops the events that no client receives
}

int CArenaAccess::ClientId(int Player) const
{
	return m_pServer->MaxClients() - 1 - m_vSlots[Player];
}

int CArenaAccess::PlayerIndex(int ClientId) const
{
	for(int i = 0; i < m_Settings.m_NumPlayers; i++)
		if(this->ClientId(i) == ClientId)
			return i;
	return -1;
}

// Players take the first of equally good places, so the order decides how a match starts.
void CArenaAccess::ShuffleSpawns()
{
	std::mt19937_64 Random(m_Settings.m_Seed);
	for(auto &vSpawns : m_pGame->m_pController->m_avSpawnPoints)
		std::shuffle(vSpawns.begin(), vSpawns.end(), Random);
}

void CArenaAccess::ConnectPlayers()
{
	if(m_Started)
		return;
	m_Started = true;

	uint64_t aSeed[2] = {m_Settings.m_Seed, 0};
	m_pGame->m_Prng.Seed(aSeed);
	ShuffleSpawns();
	for(int i = 0; i < m_Settings.m_NumPlayers; i++)
	{
		int Id = ClientId(i);
		if(m_ppNames)
			m_pServer->SetClientName(Id, m_ppNames[i]);
		if(m_ppClans)
			m_pServer->SetClientClan(Id, m_ppClans[i]);
		CTeeInfo Info(SKINS[i % std::size(SKINS)], 0, 0, 0);
		Info.ToSixup(); // for Teeworlds 0.7 clients
		m_pGame->m_apPlayers[Id]->SetTeeInfos(Info);
	}
	m_pGame->m_pController->StartRound();
}

void CArenaAccess::WelcomeSpectators()
{
	for(int i = 0; i < m_pServer->MaxClients() - m_Settings.m_NumPlayers; i++)
	{
		CPlayer *pPlayer = m_pServer->ClientIngame(i) ? m_pGame->m_apPlayers[i] : nullptr;
		if(pPlayer && !m_aWatching[i])
			pPlayer->SetSpectatorId(ClientId(0));
		m_aWatching[i] = pPlayer != nullptr;
	}
}

void CArenaAccess::ApplyInputs(const ArenaInput *pInputs)
{
	// A shot has its effect immediately, so the first of two players that shoot
	// in the same tick wins. A random order gives all players the same chance.
	std::shuffle(m_vInputOrder.begin(), m_vInputOrder.end(), m_Random);
	for(int i : m_vInputOrder)
	{
		int Id = ClientId(i);
		const ArenaInput &In = pInputs[i];
		CCharacter *pChr = m_pGame->GetPlayerChar(Id);

		CNetObj_PlayerInput Input = {0};
		Input.m_PlayerFlags = PLAYERFLAG_PLAYING;
		Input.m_Direction = (In.direction > 0) - (In.direction < 0);
		Input.m_Jump = In.jump != 0;
		Input.m_Hook = In.hook != 0;
		if(In.weapon >= ARENA_WEAPON_HAMMER && In.weapon <= ARENA_WEAPON_LASER)
			Input.m_WantedWeapon = In.weapon;

		float Length = std::hypot(In.aim_x, In.aim_y);
		if(std::isfinite(Length) && Length > 1e-3f)
		{
			Input.m_TargetX = round_to_int(In.aim_x / Length * 1000.0f);
			Input.m_TargetY = round_to_int(In.aim_y / Length * 1000.0f);
		}
		else
			Input.m_TargetX = 1000;

		// The low bit of the counter is the button. The hammer fires once per
		// press, and the server ignores a held button after a spawn. Thus, a
		// held button presses again on every tick.
		int &Fire = m_aFireCount[i];
		bool Pressed = !pChr || (In.fire && !pChr->m_FreezeTime);
		if(!Pressed)
			Fire += Fire & 1;
		else
			Fire += (Fire & 1) ? 2 : 1;
		Fire &= INPUT_STATE_MASK;
		Input.m_Fire = Fire;

		// The server takes the input for the next tick from the client.
		CServer::CClient &Client = m_pServer->m_aClients[Id];
		Client.m_LatestInput.m_GameTick = m_pServer->Tick() + 1;
		mem_copy(Client.m_LatestInput.m_aData, &Input, sizeof(Input));
		Client.m_aInputs[0] = Client.m_LatestInput;
		Client.m_CurrentInput = 0;
		m_pGame->OnClientDirectInput(Id, &Input);
		// This fires the weapon. The live server repeats the call in its own order, which then has no effect.
		m_pGame->OnClientPredictedEarlyInput(Id, &Input);
	}
}

void CArenaAccess::ReadPlayer(int Player, ArenaPlayer *pOut) const
{
	CPlayer *pPlayer = m_pGame->m_apPlayers[ClientId(Player)];
	pOut->id = Player;
	pOut->last_touched_by = pPlayer->m_LastToucher ? PlayerIndex(pPlayer->m_LastToucher->m_ClientId) : -1;
	pOut->hooked_player = -1;
	pOut->score = pPlayer->m_Score;
	pOut->kills = pPlayer->m_RoundStats.m_Kills;
	pOut->deaths = pPlayer->m_RoundStats.m_Deaths;

	CCharacter *pChr = pPlayer->GetCharacter();
	if(!pChr)
		return;
	const CCharacterCore &Core = pChr->m_Core;
	pOut->alive = 1;
	pOut->x = Core.m_Pos.x;
	pOut->y = Core.m_Pos.y;
	pOut->vx = Core.m_Vel.x;
	pOut->vy = Core.m_Vel.y;
	pOut->aim_x = std::cos(Core.m_Angle / 256.0f);
	pOut->aim_y = std::sin(Core.m_Angle / 256.0f);
	pOut->frozen_ticks = pChr->m_FreezeTime;
	pOut->weapon = pChr->GetActiveWeapon() + 1;
	for(int Weapon = 0; Weapon < NUM_WEAPONS; Weapon++)
		pOut->reload_ticks[Weapon + 1] = pChr->m_aReloadTimers[Weapon];
	pOut->grounded = pChr->IsGrounded();
	pOut->air_jump_used = (Core.m_Jumped & 2) != 0;
	pOut->hook_x = Core.m_HookPos.x;
	pOut->hook_y = Core.m_HookPos.y;
	if(Core.m_HookState == HOOK_IDLE)
		pOut->hook_state = ARENA_HOOK_IDLE;
	else if(Core.m_HookState == HOOK_FLYING)
		pOut->hook_state = ARENA_HOOK_FLYING;
	else if(Core.m_HookState == HOOK_GRABBED)
		pOut->hook_state = ARENA_HOOK_ATTACHED;
	else
		pOut->hook_state = ARENA_HOOK_RETRACTED;
	pOut->hooked_player = PlayerIndex(Core.HookedPlayer());
}

void CArenaAccess::ReadState(ArenaState *pState) const
{
	*pState = {};
	pState->tick = m_pServer->Tick() - m_pGame->m_pController->m_GameStartTick;
	pState->ticks_left = std::max(0, m_Settings.m_MaxTicks - pState->tick);
	pState->paused = m_pGame->m_World.m_Paused;
	pState->num_players = m_Settings.m_NumPlayers;
	for(int i = 0; i < m_Settings.m_NumPlayers; i++)
		ReadPlayer(i, &pState->players[i]);
}
