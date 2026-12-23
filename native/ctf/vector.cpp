#include "match.h"
#include "policy.h"

#include <algorithm>
#include <cmath>
#include <condition_variable>
#include <functional>
#include <mutex>
#include <thread>
#include <vector>

namespace {

// Per-player changes since the last step. arena/ctf/train.py weights them into a
// reward and uses the same order.
enum
{
	SIGNAL_KILL,
	SIGNAL_DEATH,
	SIGNAL_DAMAGE_DEALT,
	SIGNAL_DAMAGE_TAKEN, // from others
	SIGNAL_FLAG_GRAB,
	SIGNAL_FLAG_RETURN,
	SIGNAL_FLAG_CAPTURE,
	SIGNAL_TEAM_CAPTURE,
	SIGNAL_ENEMY_CAPTURE,
	SIGNAL_TEAM_CARRY,  // how far the team moved the enemy flag home, 1 is the whole way
	SIGNAL_ENEMY_CARRY,
	SIGNAL_TO_ENEMY_FLAG, // tiles moved towards a flag that nobody on the team carries
	SIGNAL_TO_OWN_FLAG,   // tiles moved towards the own flag while it is away
	SIGNAL_HEALING,
	SIGNAL_BOOST, // speed gained along the path from an own explosion, 1 is about a jump
	NUM_SIGNALS
};

class CWorkers
{
	std::vector<std::thread> m_Threads;
	std::mutex m_Lock;
	std::condition_variable m_Start, m_Finish;
	std::function<void(int)> m_Job;
	std::atomic<int> m_Next{0};
	int m_Count = 0;
	int m_Generation = 0;
	int m_Busy = 0;
	bool m_Stop = false;

	void Drain()
	{
		for(int i = m_Next++; i < m_Count; i = m_Next++)
			m_Job(i);
	}

	void Loop()
	{
		int Seen = 0;
		while(true)
		{
			{
				std::unique_lock<std::mutex> Lock(m_Lock);
				m_Start.wait(Lock, [&] { return m_Stop || m_Generation != Seen; });
				if(m_Stop)
					return;
				Seen = m_Generation;
			}
			Drain();
			std::lock_guard<std::mutex> Lock(m_Lock);
			if(--m_Busy == 0)
				m_Finish.notify_one();
		}
	}

public:
	explicit CWorkers(int Threads)
	{
		for(int i = 1; i < Threads; i++)
			m_Threads.emplace_back([this] { Loop(); });
	}
	~CWorkers()
	{
		{
			std::lock_guard<std::mutex> Lock(m_Lock);
			m_Stop = true;
		}
		m_Start.notify_all();
		for(std::thread &t : m_Threads)
			t.join();
	}
	void Run(int Count, std::function<void(int)> Job)
	{
		{
			std::lock_guard<std::mutex> Lock(m_Lock);
			m_Job = std::move(Job);
			m_Count = Count;
			m_Next = 0;
			m_Busy = m_Threads.size();
			m_Generation++;
		}
		m_Start.notify_all();
		Drain();
		std::unique_lock<std::mutex> Lock(m_Lock);
		m_Finish.wait(Lock, [&] { return m_Busy == 0; });
	}
};

struct CSlot
{
	ArenaMap *m_pMap = nullptr;
	std::unique_ptr<ArenaMatch> m_pMatch;
	ArenaState m_State;
	ArenaState m_Previous;
	int m_aSelfDamage[ARENA_MAX_PLAYERS] = {0};
	uint64_t m_Random = 0;
	int m_EndTick = 0;
};

float Uniform(uint64_t *pState) { return NextRandom(pState) / 4294967296.0f; }

// How far `Team` has moved the enemy flag towards its own stand.
float CarryProgress(ArenaMap *pMap, const ArenaState &State, int Team)
{
	const ArenaFlag &Flag = State.flags[Team ^ 1];
	const ArenaFlag &Home = State.flags[Team];
	if(Flag.status == ARENA_FLAG_AT_STAND)
		return 0;
	float Whole = pMap->Distance(Flag.stand_x, Flag.stand_y, Home.stand_x, Home.stand_y);
	float Rest = pMap->Distance(Flag.x, Flag.y, Home.stand_x, Home.stand_y);
	float Progress = 1.0f - Rest / Whole;
	// On a detour, progress along that route counts, so that an escape costs nothing.
	for(int Detour : pMap->Detours(Home.stand_x, Home.stand_y, Flag.stand_x, Flag.stand_y))
	{
		if(Detour < 0)
			break;
		float x = pMap->CenterX(Detour), y = pMap->CenterY(Detour);
		float Last = pMap->Distance(x, y, Home.stand_x, Home.stand_y);
		if(Last < Rest)
			Progress = std::max(Progress, 1.0f - (pMap->Distance(Flag.x, Flag.y, x, y) + Last) / (pMap->Distance(Flag.stand_x, Flag.stand_y, x, y) + Last));
	}
	return std::clamp(Progress, 0.0f, 1.0f);
}

}

struct ArenaVector
{
	std::vector<CSlot> m_Slots;
	int m_TeamSize;
	int m_MaxTicks;
	int m_FrameSkip;
	float m_ScatterProbability;
	CWorkers m_Workers;

	explicit ArenaVector(int Threads) : m_Workers(Threads) {}

	int NumPlayers() const { return m_TeamSize * 2; }

	void Reset(CSlot &Slot, bool First)
	{
		Slot.m_pMatch.reset(new ArenaMatch(Slot.m_pMap, m_TeamSize, ((uint64_t)NextRandom(&Slot.m_Random) << 32) | NextRandom(&Slot.m_Random), m_MaxTicks));
		// Matches start with different lengths so that they do not all end together.
		Slot.m_EndTick = First ? (int)(m_MaxTicks * (0.1f + 0.9f * Uniform(&Slot.m_Random))) : m_MaxTicks;
		if(Uniform(&Slot.m_Random) < m_ScatterProbability)
		{
			if(Uniform(&Slot.m_Random) < 0.5f)
				Chase(Slot);
			else
				Scatter(Slot);
		}
		for(int i = 0; i < NumPlayers(); i++)
			Slot.m_aSelfDamage[i] = Slot.m_pMatch->m_Access.SelfDamage(i);
		Slot.m_pMatch->m_Access.ReadState(&Slot.m_State);
	}

	// Starts from a random position, sometimes with a flag already taken.
	void Scatter(CSlot &Slot)
	{
		ArenaMap *pMap = Slot.m_pMap;
		CArenaAccess &Access = Slot.m_pMatch->m_Access;
		Access.ReadState(&Slot.m_State);
		const ArenaFlag *pFlags = Slot.m_State.flags;
		for(int i = 0; i < NumPlayers(); i++)
			for(int Try = 0; Try < 100; Try++)
			{
				int Tile = NextRandom(&Slot.m_Random) % (pMap->m_Width * pMap->m_Height);
				float x = (Tile % pMap->m_Width + 0.5f) * ArenaMap::TILE;
				float y = (Tile / pMap->m_Width + 0.5f) * ArenaMap::TILE;
				if(!pMap->Free(Tile) || pMap->Distance(x, y, pFlags[0].stand_x, pFlags[0].stand_y) > 1000)
					continue;
				Access.Place(i, x, y, 1 + NextRandom(&Slot.m_Random) % 10, NextRandom(&Slot.m_Random) % 11, NextRandom(&Slot.m_Random) % ARENA_NUM_WEAPONS);
				break;
			}
		for(int Team = 0; Team < 2; Team++)
			if(Uniform(&Slot.m_Random) < 0.3f)
				Access.GiveFlag(Team * m_TeamSize + NextRandom(&Slot.m_Random) % m_TeamSize);
	}

	// Puts a player on a random tile for which `Accept(x, y)` is true.
	template<typename F>
	bool PlaceWhere(CSlot &Slot, int Player, int Health, int Weapon, F Accept)
	{
		ArenaMap *pMap = Slot.m_pMap;
		for(int Try = 0; Try < 2000; Try++)
		{
			int Tile = NextRandom(&Slot.m_Random) % (pMap->m_Width * pMap->m_Height);
			float x = pMap->CenterX(Tile), y = pMap->CenterY(Tile);
			if(!pMap->Free(Tile) || !Accept(x, y))
				continue;
			Slot.m_pMatch->m_Access.Place(Player, x, y, Health, NextRandom(&Slot.m_Random) % 11, Weapon);
			return true;
		}
		return false;
	}

	// Starts with a flag carrier on its way home and enemies close behind.
	void Chase(CSlot &Slot)
	{
		ArenaMap *pMap = Slot.m_pMap;
		CArenaAccess &Access = Slot.m_pMatch->m_Access;
		Access.ReadState(&Slot.m_State);
		int Team = NextRandom(&Slot.m_Random) % 2;
		int Carrier = Team * m_TeamSize + NextRandom(&Slot.m_Random) % m_TeamSize;
		const ArenaFlag &Home = Slot.m_State.flags[Team], &Away = Slot.m_State.flags[Team ^ 1];
		float Whole = pMap->Distance(Away.stand_x, Away.stand_y, Home.stand_x, Home.stand_y);
		float Start = 0, StartX = 0, StartY = 0;
		int Weapon = Uniform(&Slot.m_Random) < 0.6f ? (int)ARENA_WEAPON_GRENADE : (int)(NextRandom(&Slot.m_Random) % ARENA_NUM_WEAPONS);
		bool Placed = PlaceWhere(Slot, Carrier, 10, Weapon, [&](float x, float y) {
			Start = pMap->Distance(x, y, Home.stand_x, Home.stand_y);
			StartX = x;
			StartY = y;
			return Start > 0.2f * Whole && Start < 1.1f * Whole;
		});
		if(!Placed)
			return;
		for(int i = 0; i < m_TeamSize; i++)
			PlaceWhere(Slot, (Team ^ 1) * m_TeamSize + i, 5 + NextRandom(&Slot.m_Random) % 6, NextRandom(&Slot.m_Random) % ARENA_NUM_WEAPONS, [&](float x, float y) {
				float Gap = pMap->Distance(x, y, StartX, StartY);
				return Gap > 6 && Gap < 30 && (i > 0 || pMap->Distance(x, y, Home.stand_x, Home.stand_y) > Start);
			});
		Access.GiveFlag(Carrier);
	}

	void Observe(const CSlot &Slot, float *pObservations, float *pViews, uint8_t *pAlive)
	{
		int Size = arena_policy_observation_size(), ViewSize = arena_policy_team_view_size();
		for(int p = 0; p < NumPlayers(); p++)
		{
			arena_policy_observe(Slot.m_pMap, &Slot.m_State, p, pObservations + p * Size);
			arena_policy_team_view(Slot.m_pMap, &Slot.m_State, p, pViews + p * ViewSize);
			pAlive[p] = Slot.m_State.players[p].alive;
		}
	}

	void Signals(CSlot &Slot, float *pSignals)
	{
		const ArenaState &Old = Slot.m_Previous, &New = Slot.m_State;
		int aCaptures[2] = {0, 0};
		float aCarry[2];
		for(int p = 0; p < NumPlayers(); p++)
			aCaptures[New.players[p].team] += New.players[p].flag_captures - Old.players[p].flag_captures;
		for(int t = 0; t < 2; t++)
		{
			// A capture ends the carry, it does not undo it.
			float Now = aCaptures[t] ? 1.0f : CarryProgress(Slot.m_pMap, New, t);
			aCarry[t] = Now - CarryProgress(Slot.m_pMap, Old, t);
		}
		for(int p = 0; p < NumPlayers(); p++)
		{
			const ArenaPlayer &a = Old.players[p], &b = New.players[p];
			float *s = pSignals + p * NUM_SIGNALS;
			std::fill_n(s, (int)NUM_SIGNALS, 0.0f);
			int t = b.team;
			s[SIGNAL_KILL] = b.kills - a.kills;
			s[SIGNAL_DEATH] = b.deaths - a.deaths;
			s[SIGNAL_DAMAGE_DEALT] = b.damage_dealt - a.damage_dealt;
			int SelfDamage = Slot.m_pMatch->m_Access.SelfDamage(p) - Slot.m_aSelfDamage[p];
			Slot.m_aSelfDamage[p] += SelfDamage;
			s[SIGNAL_DAMAGE_TAKEN] = b.damage_taken - a.damage_taken - SelfDamage;
			s[SIGNAL_FLAG_GRAB] = b.flag_grabs - a.flag_grabs;
			s[SIGNAL_FLAG_RETURN] = b.flag_returns - a.flag_returns;
			s[SIGNAL_FLAG_CAPTURE] = b.flag_captures - a.flag_captures;
			s[SIGNAL_TEAM_CAPTURE] = aCaptures[t];
			s[SIGNAL_ENEMY_CAPTURE] = aCaptures[t ^ 1];
			s[SIGNAL_TEAM_CARRY] = aCarry[t];
			s[SIGNAL_ENEMY_CARRY] = aCarry[t ^ 1];
			if(!a.alive || !b.alive || b.deaths != a.deaths)
				continue;
			s[SIGNAL_HEALING] = std::max(0, b.health + b.armor - a.health - a.armor);
			if(SelfDamage > 0)
			{
				float x, y;
				PolicyHeading(Slot.m_pMap, Old, p, &x, &y);
				s[SIGNAL_BOOST] = std::clamp(((b.vx - a.vx) * x + (b.vy - a.vy) * y) / 12.0f, 0.0f, 1.5f);
			}
			auto Approach = [&](const ArenaFlag &f) {
				float Moved = Slot.m_pMap->Distance(a.x, a.y, f.x, f.y) - Slot.m_pMap->Distance(b.x, b.y, f.x, f.y);
				return std::clamp(Moved, -5.0f, 5.0f);
			};
			if(New.flags[t ^ 1].status != ARENA_FLAG_CARRIED)
				s[SIGNAL_TO_ENEMY_FLAG] = Approach(New.flags[t ^ 1]);
			if(New.flags[t].status != ARENA_FLAG_AT_STAND)
				s[SIGNAL_TO_OWN_FLAG] = Approach(New.flags[t]);
		}
	}

	void Step(CSlot &Slot, const int32_t *pActions, float *pObservations, float *pViews, uint8_t *pAlive, float *pSignals, uint8_t *pDone)
	{
		int Heads = arena_policy_num_heads();
		ArenaInput aInputs[ARENA_MAX_PLAYERS];
		Slot.m_Previous = Slot.m_State;
		for(int i = 0; i < m_FrameSkip; i++)
		{
			for(int p = 0; p < NumPlayers(); p++)
				arena_policy_decode(Slot.m_pMap, &Slot.m_State, p, pActions + p * Heads, &aInputs[p]);
			Slot.m_pMatch->Step(aInputs);
			Slot.m_pMatch->m_Access.ReadState(&Slot.m_State);
		}
		Signals(Slot, pSignals);
		*pDone = Slot.m_State.tick >= Slot.m_EndTick;
		if(*pDone)
			Reset(Slot, false);
		Observe(Slot, pObservations, pViews, pAlive);
	}
};

int arena_vector_num_signals() { return NUM_SIGNALS; }

ArenaVector *arena_vector_create(ArenaMap *const *maps, int num_maps, int num_matches, int team_size,
	int num_threads, uint64_t seed, int max_ticks, int frame_skip, float scatter_probability)
{
	ArenaVector *pVector = new ArenaVector(num_threads);
	pVector->m_Slots.resize(num_matches);
	pVector->m_TeamSize = team_size;
	pVector->m_MaxTicks = max_ticks;
	pVector->m_FrameSkip = frame_skip;
	pVector->m_ScatterProbability = scatter_probability;
	pVector->m_Workers.Run(num_matches, [&](int i) {
		CSlot &Slot = pVector->m_Slots[i];
		Slot.m_pMap = maps[i % num_maps];
		Slot.m_Random = seed + i * 0x9e3779b97f4a7c15ull;
		pVector->Reset(Slot, true);
	});
	return pVector;
}

void arena_vector_destroy(ArenaVector *vector) { delete vector; }

void arena_vector_observe(ArenaVector *vector, float *observations, float *team_views, uint8_t *alive)
{
	int Players = vector->NumPlayers(), Size = arena_policy_observation_size(), ViewSize = arena_policy_team_view_size();
	vector->m_Workers.Run(vector->m_Slots.size(), [=](int i) {
		vector->Observe(vector->m_Slots[i], observations + (size_t)i * Players * Size,
			team_views + (size_t)i * Players * ViewSize, alive + i * Players);
	});
}

void arena_vector_step(ArenaVector *vector, const int32_t *actions, float *observations, float *team_views, uint8_t *alive,
	float *signals, uint8_t *done)
{
	int Players = vector->NumPlayers(), Size = arena_policy_observation_size(), Heads = arena_policy_num_heads();
	int ViewSize = arena_policy_team_view_size();
	vector->m_Workers.Run(vector->m_Slots.size(), [=](int i) {
		vector->Step(vector->m_Slots[i], actions + i * Players * Heads, observations + (size_t)i * Players * Size,
			team_views + (size_t)i * Players * ViewSize, alive + i * Players, signals + i * Players * NUM_SIGNALS, done + i);
	});
}
