#include "game.h"

#include <base/math.h>
#include <engine/shared/config.h>
#include <engine/storage.h>
#include <game/server/entities/character.h>
#include <game/server/entities/flag.h>
#include <game/server/entities/pickup.h>
#include <game/server/entities/projectile.h>
#include <game/server/gamecontext.h>
#include <game/server/gamecontroller.h>
#include <game/server/player.h>

#include <cmath>
#include <cstdio>
#include <cstring>
#include <string>

thread_local uint64_t g_RandomState = 0x9e3779b97f4a7c15ull;

uint32_t NextRandom(uint64_t *pState)
{
	// SplitMix64
	uint64_t z = (*pState += 0x9e3779b97f4a7c15ull);
	z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ull;
	z = (z ^ (z >> 27)) * 0x94d049bb133111ebull;
	return (uint32_t)((z ^ (z >> 31)) >> 32);
}

int random_int() { return NextRandom(&g_RandomState) & 0x7fffffff; }

namespace {

// Reads game data from one directory and writes only below the run directory.
class CDataStorage : public IStorage
{
	std::string m_DataDir;
	std::string m_RunDir;

	std::string Path(const char *pFilename, int Flags) const
	{
		if(pFilename[0] == '/')
			return pFilename;
		return (Flags == IOFLAG_WRITE ? m_RunDir : m_DataDir) + "/" + pFilename;
	}

public:
	CDataStorage(const char *pDataDir, const char *pRunDir) : m_DataDir(pDataDir), m_RunDir(pRunDir ? pRunDir : "") {}

	void ListDirectory(int Type, const char *pPath, FS_LISTDIR_CALLBACK pfnCallback, void *pUser) override
	{
		fs_listdir((m_DataDir + "/" + pPath).c_str(), pfnCallback, 0, pUser);
	}
	IOHANDLE OpenFile(const char *pFilename, int Flags, int Type, char *pBuffer, int BufferSize, FCheckCallback pfnCheckCB, const void *pCheckCBData) override
	{
		if(Flags == IOFLAG_WRITE && m_RunDir.empty())
			return 0;
		std::string Full = Path(pFilename, Flags);
		if(pBuffer)
			str_copy(pBuffer, Full.c_str(), BufferSize);
		IOHANDLE Handle = io_open(Full.c_str(), Flags);
		if(Handle && pfnCheckCB && !pfnCheckCB(Handle, pCheckCBData))
		{
			io_close(Handle);
			return 0;
		}
		return Handle;
	}
	bool ReadFile(const char *pFilename, int Type, void **ppResult, unsigned *pResultLen) override
	{
		IOHANDLE Handle = OpenFile(pFilename, IOFLAG_READ, Type, 0, 0, 0, 0);
		if(!Handle)
		{
			*ppResult = 0;
			*pResultLen = 0;
			return false;
		}
		io_read_all(Handle, ppResult, pResultLen);
		io_close(Handle);
		return true;
	}
	char *ReadFileStr(const char *pFilename, int Type) override
	{
		IOHANDLE Handle = OpenFile(pFilename, IOFLAG_READ, Type, 0, 0, 0, 0);
		if(!Handle)
			return 0;
		char *pResult = io_read_all_str(Handle);
		io_close(Handle);
		return pResult;
	}
	bool FindFile(const char *pFilename, const char *pPath, int Type, char *pBuffer, int BufferSize) override
	{
		std::string Name = std::string(pPath) + "/" + pFilename;
		IOHANDLE Handle = OpenFile(Name.c_str(), IOFLAG_READ, Type, pBuffer, BufferSize, 0, 0);
		if(!Handle)
			return false;
		io_close(Handle);
		return true;
	}
	bool FindFile(const char *pFilename, const char *pPath, int Type, char *pBuffer, int BufferSize, const SHA256_DIGEST *, unsigned, unsigned) override
	{
		return FindFile(pFilename, pPath, Type, pBuffer, BufferSize);
	}
	bool RemoveFile(const char *, int) override { return false; }
	bool RenameFile(const char *, const char *, int) override { return false; }
	bool CreateFolder(const char *pFoldername, int Type) override
	{
		return !m_RunDir.empty() && fs_makedir((m_RunDir + "/" + pFoldername).c_str()) == 0;
	}
	void GetCompletePath(int Type, const char *pDir, char *pBuffer, unsigned BufferSize) override
	{
		str_copy(pBuffer, (m_RunDir + "/" + pDir).c_str(), BufferSize);
	}
	bool GetHashAndSize(const char *, int, SHA256_DIGEST *, unsigned *, unsigned *) override { return false; }
};

class CMemoryStorage : public CDataStorage
{
	const std::vector<char> &m_File;

public:
	explicit CMemoryStorage(const std::vector<char> &File) : CDataStorage("", nullptr), m_File(File) {}

	IOHANDLE OpenFile(const char *, int Flags, int, char *, int, FCheckCallback, const void *) override
	{
		if(Flags != IOFLAG_READ)
			return 0;
		return (IOHANDLE)fmemopen(const_cast<char *>(m_File.data()), m_File.size(), "rb");
	}
};

const char *const BODIES[] = {"kitty", "bear", "fox", "koala", "piglet", "raccoon", "mouse", "standard"};

}

IStorage *CreateDataStorage(const char *data_dir, const char *run_dir)
{
	return new CDataStorage(data_dir, run_dir);
}

IStorage *CreateMemoryStorage(const std::vector<char> &File)
{
	return new CMemoryStorage(File);
}

int CArenaAccess::PlayerIndex(int ClientID) const
{
	int i = ClientID - m_FirstClientID;
	if(i < 0 || i >= NumPlayers())
		return -1;
	return i / 2 + (i & 1) * m_TeamSize;
}

void CArenaAccess::ConnectPlayers()
{
	for(int i = 0; i < NumPlayers(); i++)
	{
		int ID = m_FirstClientID + i;
		if(m_pGame->m_apPlayers[ID])
			continue;
		m_pGame->OnClientConnected(ID, true, false);
		CPlayer *pPlayer = m_pGame->m_apPlayers[ID];
		const char *aParts[NUM_SKINPARTS] = {BODIES[(i / 2) % (sizeof(BODIES) / sizeof(BODIES[0]))], "", "", "standard", "standard", "standard"};
		for(int p = 0; p < NUM_SKINPARTS; p++)
			str_copy(pPlayer->m_TeeInfos.m_aaSkinPartNames[p], aParts[p], sizeof(pPlayer->m_TeeInfos.m_aaSkinPartNames[p]));
		int Team = i & 1;
		if(pPlayer->GetTeam() != Team)
			m_pGame->m_pController->DoTeamChange(pPlayer, Team, false);
		m_pGame->m_pController->OnPlayerConnect(pPlayer);
		m_aFireCount[PlayerIndex(ID)] = 0;
	}
}

void CArenaAccess::ApplyInputs(const ArenaInput *pInputs)
{
	for(int i = 0; i < NumPlayers(); i++)
	{
		int ID = ClientID(i);
		const ArenaInput &In = pInputs[i];
		CCharacter *pChr = m_pGame->GetPlayerChar(ID);
		int &Fire = m_aFireCount[i];

		CNetObj_PlayerInput Input;
		mem_zero(&Input, sizeof(Input));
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

		// The low bit of the counter is the button. Hammer and gun fire once per
		// press, so a held button presses again on every tick.
		bool Pressed = pChr ? In.fire != 0 : true;
		if(!Pressed)
			Fire += Fire & 1;
		else if(!(Fire & 1))
			Fire += 1;
		else if(!pChr || pChr->m_ActiveWeapon == WEAPON_HAMMER || pChr->m_ActiveWeapon == WEAPON_GUN || pChr->m_ActiveWeapon == WEAPON_NINJA)
			Fire += 2;
		Fire &= INPUT_STATE_MASK;
		Input.m_Fire = Fire;

		m_pGame->OnClientDirectInput(ID, &Input);
		m_pGame->OnClientPredictedInput(ID, &Input);
	}
}

int CArenaAccess::MatchTick() const
{
	return m_pGame->Server()->Tick() - m_pGame->m_pController->m_GameStartTick;
}

bool CArenaAccess::AllAlive() const
{
	for(int i = 0; i < NumPlayers(); i++)
		if(!m_pGame->GetPlayerChar(ClientID(i)))
			return false;
	return true;
}

void CArenaAccess::RestartClock()
{
	m_pGame->m_pController->m_GameStartTick = m_pGame->Server()->Tick();
}

void CArenaAccess::ReadState(ArenaState *pState) const
{
	IServer *pServer = m_pGame->Server();
	IGameController *pController = m_pGame->m_pController;
	int Tick = pServer->Tick();

	pState->tick = MatchTick();
	pState->ticks_left = max(0, m_MaxTicks - pState->tick);
	pState->paused = m_pGame->m_World.m_Paused;
	pState->score[0] = pController->m_aTeamscore[0];
	pState->score[1] = pController->m_aTeamscore[1];

	pState->num_players = NumPlayers();
	for(int i = 0; i < NumPlayers(); i++)
	{
		int ID = ClientID(i);
		ArenaPlayer &Out = pState->players[i];
		mem_zero(&Out, sizeof(Out));
		Out.id = i;
		Out.team = i / m_TeamSize;
		Out.hooked_player = -1;
		CPlayer *pPlayer = m_pGame->m_apPlayers[ID];
		if(!pPlayer)
			continue;
		Out.score = pPlayer->m_Score;
		Out.kills = pPlayer->m_Stats.m_Kills;
		Out.deaths = pPlayer->m_Stats.m_Deaths;
		Out.damage_dealt = pPlayer->m_Stats.m_DamageDealt;
		Out.damage_taken = pPlayer->m_Stats.m_DamageTaken;
		Out.flag_grabs = pPlayer->m_Stats.m_FlagGrabs;
		Out.flag_returns = pPlayer->m_Stats.m_FlagReturns;
		Out.flag_captures = pPlayer->m_Stats.m_FlagCaptures;

		CCharacter *pChr = pPlayer->GetCharacter();
		if(!pChr)
			continue;
		CCharacterCore &Core = pChr->m_Core;
		Out.alive = 1;
		Out.x = Core.m_Pos.x;
		Out.y = Core.m_Pos.y;
		Out.vx = Core.m_Vel.x;
		Out.vy = Core.m_Vel.y;
		Out.aim_x = std::cos(Core.m_Angle / 256.0f);
		Out.aim_y = std::sin(Core.m_Angle / 256.0f);
		Out.health = pChr->m_Health;
		Out.armor = pChr->m_Armor;
		Out.weapon = pChr->m_ActiveWeapon + 1;
		for(int w = 0; w < NUM_WEAPONS; w++)
		{
			Out.has_weapon[w + 1] = pChr->m_aWeapons[w].m_Got;
			Out.ammo[w + 1] = pChr->m_aWeapons[w].m_Got ? pChr->m_aWeapons[w].m_Ammo : 0;
		}
		Out.reload_ticks = pChr->m_ReloadTimer;
		Out.grounded = pChr->IsGrounded();
		Out.air_jump_used = (Core.m_Jumped & 2) != 0;
		Out.hook_x = Core.m_HookPos.x;
		Out.hook_y = Core.m_HookPos.y;
		if(Core.m_HookState == HOOK_IDLE)
			Out.hook_state = ARENA_HOOK_IDLE;
		else if(Core.m_HookState == HOOK_FLYING)
			Out.hook_state = ARENA_HOOK_FLYING;
		else if(Core.m_HookState == HOOK_GRABBED)
			Out.hook_state = ARENA_HOOK_ATTACHED;
		else
			Out.hook_state = ARENA_HOOK_RETRACTED;
		if(Core.m_HookedPlayer >= 0)
			Out.hooked_player = PlayerIndex(Core.m_HookedPlayer);
	}

	for(CFlag *pFlag = (CFlag *)m_pGame->m_World.FindFirst(CGameWorld::ENTTYPE_FLAG); pFlag; pFlag = (CFlag *)pFlag->TypeNext())
	{
		ArenaFlag &Out = pState->flags[pFlag->m_Team];
		Out.x = pFlag->m_Pos.x;
		Out.y = pFlag->m_Pos.y;
		Out.stand_x = pFlag->m_StandPos.x;
		Out.stand_y = pFlag->m_StandPos.y;
		Out.carrier = -1;
		Out.return_ticks = 0;
		if(pFlag->m_pCarrier)
		{
			Out.status = ARENA_FLAG_CARRIED;
			Out.carrier = PlayerIndex(pFlag->m_pCarrier->GetPlayer()->GetCID());
		}
		else if(pFlag->m_AtStand)
			Out.status = ARENA_FLAG_AT_STAND;
		else
		{
			Out.status = ARENA_FLAG_DROPPED;
			Out.return_ticks = max(0, pFlag->m_DropTick + pServer->TickSpeed() * 30 - Tick);
		}
	}

	int n = 0;
	for(CPickup *pPickup = (CPickup *)m_pGame->m_World.FindFirst(CGameWorld::ENTTYPE_PICKUP); pPickup && n < ARENA_MAX_PICKUPS; pPickup = (CPickup *)pPickup->TypeNext())
	{
		ArenaPickup &Out = pState->pickups[n++];
		Out.x = pPickup->m_Pos.x;
		Out.y = pPickup->m_Pos.y;
		Out.type = pPickup->m_Type;
		Out.available = pPickup->m_SpawnTick < 0;
		Out.respawn_ticks = Out.available ? 0 : max(0, pPickup->m_SpawnTick - Tick);
	}
	pState->num_pickups = n;

	n = 0;
	for(CProjectile *p = (CProjectile *)m_pGame->m_World.FindFirst(CGameWorld::ENTTYPE_PROJECTILE); p && n < ARENA_MAX_PROJECTILES; p = (CProjectile *)p->TypeNext())
	{
		float Time = (Tick - p->m_StartTick) / (float)pServer->TickSpeed();
		vec2 Now = p->GetPos(Time);
		vec2 Next = p->GetPos(Time + 1.0f / pServer->TickSpeed());
		ArenaProjectile &Out = pState->projectiles[n++];
		Out.x = Now.x;
		Out.y = Now.y;
		Out.vx = Next.x - Now.x;
		Out.vy = Next.y - Now.y;
		Out.weapon = p->m_Weapon + 1;
		Out.team = p->m_OwnerTeam;
	}
	pState->num_projectiles = n;
}

int CArenaAccess::SelfDamage(int Player) const
{
	CPlayer *pPlayer = m_pGame->m_apPlayers[ClientID(Player)];
	return pPlayer ? pPlayer->m_Stats.m_SelfDamage : 0;
}

void CArenaAccess::Place(int Player, float x, float y, int Health, int Armor, int Weapon)
{
	CCharacter *pChr = m_pGame->GetPlayerChar(ClientID(Player));
	if(!pChr)
		return;
	pChr->m_Pos = vec2(x, y);
	pChr->m_Core.m_Pos = pChr->m_Pos;
	pChr->m_Core.m_Vel = vec2(0, 0);
	pChr->m_Health = Health;
	pChr->m_Armor = Armor;
	if(Weapon >= ARENA_WEAPON_SHOTGUN && Weapon <= ARENA_WEAPON_LASER)
	{
		pChr->GiveWeapon(Weapon - 1, 10);
		pChr->SetWeapon(Weapon - 1);
	}
}

void CArenaAccess::GiveFlag(int Player)
{
	CCharacter *pChr = m_pGame->GetPlayerChar(ClientID(Player));
	int EnemyTeam = Player / m_TeamSize ^ 1;
	for(CFlag *pFlag = (CFlag *)m_pGame->m_World.FindFirst(CGameWorld::ENTTYPE_FLAG); pChr && pFlag; pFlag = (CFlag *)pFlag->TypeNext())
		if(pFlag->m_Team == EnemyTeam)
		{
			pFlag->Grab(pChr);
			pFlag->m_Pos = pChr->m_Pos;
		}
}
