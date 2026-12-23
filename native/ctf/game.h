// Shared access to a running CTF game, used by offline matches and the live server.
#pragma once
#include "arena.h"
#include "map_file.h"

class CGameContext;

struct CArenaAccess
{
	CGameContext *m_pGame = nullptr;
	int m_TeamSize = 0;
	int m_FirstClientID = 0; // bots use client IDs from here, red and blue in turn
	int m_MaxTicks = 0;
	int m_aFireCount[ARENA_MAX_PLAYERS] = {0};

	int NumPlayers() const { return m_TeamSize * 2; }
	int ClientID(int Player) const { return m_FirstClientID + (Player % m_TeamSize) * 2 + Player / m_TeamSize; }
	int PlayerIndex(int ClientID) const;

	void ConnectPlayers();
	void ApplyInputs(const ArenaInput *pInputs);
	void ReadState(ArenaState *pState) const;
	int SelfDamage(int Player) const;
	int MatchTick() const;
	bool AllAlive() const;
	void RestartClock();

	// Start positions for training.
	void Place(int Player, float x, float y, int Health, int Armor, int Weapon);
	void GiveFlag(int Player);
};

// Random numbers of the game world that the current thread runs.
extern thread_local uint64_t g_RandomState;
uint32_t NextRandom(uint64_t *pState);
