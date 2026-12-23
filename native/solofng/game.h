// A solofng game on the ddnet-insta server, used by offline matches and the live server.
#pragma once
#include "arena.h"

#include <memory>
#include <random>
#include <vector>

class CCharacter;
class CGameContext;
class CServer;
class IKernel;

struct CServerSettings
{
	const char *m_pDataDir;
	const char *m_pRunDir;
	const char *m_pMap;
	int m_NumPlayers;
	uint64_t m_Seed;
	int m_MaxTicks;
};

// The ddnet-insta patch gives this structure access to the game.
struct CArenaAccess
{
	explicit CArenaAccess(const CServerSettings &Settings);
	~CArenaAccess();

	// Prepares a game world without network connections.
	void StartOffline();
	void StepOffline(const ArenaInput *pInputs);
	void StopOffline();

	// Connects missing players. A new round starts when all are there.
	void ConnectPlayers();
	void ApplyInputs(const ArenaInput *pInputs);
	void ReadState(ArenaState *pState) const;
	// New spectators follow a player at first. They can change the view in the client.
	void WelcomeSpectators();

	int ClientId(int Player) const;
	int PlayerIndex(int ClientId) const;

	CServerSettings m_Settings;
	std::unique_ptr<IKernel> m_pKernel;
	CServer *m_pServer;
	CGameContext *m_pGame;
	const char *const *m_ppNames = nullptr;
	const char *const *m_ppClans = nullptr;

private:
	void ShuffleSpawns();
	void ReadPlayer(int Player, ArenaPlayer *pOut) const;

	bool m_Started = false;
	std::mt19937_64 m_Random;
	std::vector<int> m_vSlots; // the place of each player in the order of the server
	std::vector<int> m_vInputOrder;
	int m_aFireCount[ARENA_MAX_PLAYERS] = {0};
	bool m_aWatching[128] = {false};
};
