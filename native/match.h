#pragma once
#include "game.h"

#include <memory>

class IConsole;
class IConfigManager;
class IEngineMap;
class IGameServer;
class IKernel;
class IStorage;
class COfflineServer;

// One CTF match without network, stepped by the caller.
struct ArenaMatch
{
	ArenaMatch(ArenaMap *pMap, int TeamSize, uint64_t Seed, int MaxTicks);
	~ArenaMatch();

	void Step(const ArenaInput *pInputs);

	CArenaAccess m_Access;
	uint64_t m_RandomState;

private:
	void Tick();

	std::unique_ptr<IKernel> m_pKernel;
	std::unique_ptr<COfflineServer> m_pServer;
	std::unique_ptr<IStorage> m_pStorage;
	std::unique_ptr<IConfigManager> m_pConfig;
	std::unique_ptr<IConsole> m_pConsole;
	std::unique_ptr<IEngineMap> m_pEngineMap;
	std::unique_ptr<IGameServer> m_pGameServer;
};
