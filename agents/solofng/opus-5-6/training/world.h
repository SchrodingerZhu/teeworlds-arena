// Geometry that the agent and the training use. geometry.py contains the same calculations.
#pragma once
#include "solofng/arena.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <queue>
#include <vector>

constexpr int TILE_SIZE = 32;
constexpr int NUM_RAYS = 32;
constexpr int RAY_SAMPLES = 24;
constexpr float RAY_STEP = 16;
constexpr int SIGHT_SAMPLES = 48;
constexpr int GOAL_BLOCK = 4; // paths lead to one tile for each block of this size
constexpr int PATH_STEPS = 4;
constexpr int UNREACHABLE = 1000000;
constexpr int COST_FOR_EACH_POINT = 40; // a better spike is worth a detour of 4 tiles for each point

// The policy sees tiles near the player, and the mean of 2x2 tiles farther away.
constexpr int NEAR_X = 6, NEAR_Y = 5;
constexpr int FAR_X = 7, FAR_Y = 6; // blocks of 2x2 tiles on each side
constexpr int PATCH_CHANNELS = 4;
constexpr int NEAR_CELLS = (2 * NEAR_X + 1) * (2 * NEAR_Y + 1);
constexpr int FAR_CELLS = (2 * FAR_X) * (2 * FAR_Y);
constexpr int PATCH_SIZE = (NEAR_CELLS + FAR_CELLS) * PATCH_CHANNELS;

struct Vec
{
	float x, y;
};
inline float distance(Vec a, Vec b) { return std::hypot(a.x - b.x, a.y - b.y); }

inline int SpikePoints(uint8_t Tile)
{
	switch(Tile)
	{
	case ARENA_TILE_SPIKE: return 3;
	case ARENA_TILE_TEAM_SPIKE: return 5;
	case ARENA_TILE_GOLD_SPIKE: return 6;
	case ARENA_TILE_GREEN_SPIKE: return 8;
	case ARENA_TILE_PURPLE_SPIKE: return 10;
	default: return 0;
	}
}

// Where a frozen player at a tile can score: path length, direction of the path, and points.
struct SpikeInfo
{
	float distance, dx, dy, points;
};

struct World
{
	ArenaMap *m_pMap;
	int m_Width, m_Height;
	std::vector<uint8_t> m_Tiles;
	std::vector<uint8_t> m_Wall, m_Danger;
	std::vector<SpikeInfo> m_aSpikes[2]; // the nearest spike, and the best spike
	std::vector<int> m_Goal;

	explicit World(ArenaMap *pMap) : m_pMap(pMap)
	{
		arena_map_size(pMap, &m_Width, &m_Height);
		m_Tiles.resize(m_Width * m_Height);
		arena_map_tiles(pMap, m_Tiles.data());
		for(uint8_t t : m_Tiles)
		{
			m_Wall.push_back(t == ARENA_TILE_SOLID || t == ARENA_TILE_UNHOOKABLE);
			m_Danger.push_back(t == ARENA_TILE_DEATH || SpikePoints(t) > 0);
		}
		FindSpikes(0, m_aSpikes[0]);
		FindSpikes(COST_FOR_EACH_POINT, m_aSpikes[1]);
		FindGoals();
	}

	int Index(float x, float y) const
	{
		int tx = std::clamp((int)std::floor(x / TILE_SIZE), 0, m_Width - 1);
		int ty = std::clamp((int)std::floor(y / TILE_SIZE), 0, m_Height - 1);
		return ty * m_Width + tx;
	}
	bool Wall(float x, float y) const { return m_Wall[Index(x, y)]; }
	Vec Center(int Tile) const { return {(Tile % m_Width + 0.5f) * TILE_SIZE, (Tile / m_Width + 0.5f) * TILE_SIZE}; }

	bool Sight(Vec a, Vec b) const
	{
		float dx = (b.x - a.x) / (SIGHT_SAMPLES - 1), dy = (b.y - a.y) / (SIGHT_SAMPLES - 1);
		for(int i = 0; i < SIGHT_SAMPLES; i++)
			if(Wall(a.x + dx * i, a.y + dy * i))
				return false;
		return true;
	}

	// The check that the server uses for lasers: one point for each unit of length.
	bool LaserPath(Vec a, Vec b) const
	{
		int End = (int)(distance(a, b) + 1);
		for(int i = 0; i <= End; i++)
		{
			float t = i / (float)End;
			if(Wall(std::floor(a.x + (b.x - a.x) * t + 0.5f), std::floor(a.y + (b.y - a.y) * t + 0.5f)))
				return false;
		}
		return true;
	}

	void Path(Vec From, Vec To, float *pDistance, Vec *pDirection) const
	{
		int Goal = m_Goal[Index(To.x, To.y)];
		Vec g = Goal >= 0 ? Center(Goal) : To, w;
		*pDistance = arena_map_distance(m_pMap, From.x, From.y, g.x, g.y);
		arena_map_waypoint(m_pMap, From.x, From.y, g.x, g.y, PATH_STEPS, &w.x, &w.y);
		float Length = distance(From, w) + 1e-3f;
		*pDirection = {(w.x - From.x) / Length, (w.y - From.y) / Length};
	}

	void Patch(int Tile, float *pOut) const
	{
		int tx = Tile % m_Width, ty = Tile / m_Width;
		std::fill_n(pOut, PATCH_SIZE, 0.0f);
		auto Add = [&](int x, int y, float Weight, float *pCell) {
			x = std::clamp(x, 0, m_Width - 1);
			y = std::clamp(y, 0, m_Height - 1);
			uint8_t t = m_Tiles[y * m_Width + x];
			pCell[0] += Weight * (t == ARENA_TILE_SOLID);
			pCell[1] += Weight * (t == ARENA_TILE_UNHOOKABLE);
			pCell[2] += Weight * (t == ARENA_TILE_DEATH);
			pCell[3] += Weight * SpikePoints(t) / 5.0f;
		};
		for(int y = -NEAR_Y; y <= NEAR_Y; y++)
			for(int x = -NEAR_X; x <= NEAR_X; x++, pOut += PATCH_CHANNELS)
				Add(tx + x, ty + y, 1, pOut);
		for(int y = -FAR_Y; y < FAR_Y; y++)
			for(int x = -FAR_X; x < FAR_X; x++, pOut += PATCH_CHANNELS)
				for(int i = 0; i < 4; i++)
					Add(tx + 2 * x + i % 2, ty + 2 * y + i / 2, 0.25f, pOut);
	}

private:
	static constexpr int STEPS[8][2] = {{1, 0}, {-1, 0}, {0, 1}, {0, -1}, {1, 1}, {-1, 1}, {1, -1}, {-1, -1}};

	// The tile in direction `Step`, or -1. A diagonal step needs both tiles beside it.
	int Neighbor(int Tile, int Step, bool ToSpike) const
	{
		int x = Tile % m_Width, y = Tile / m_Width, dx = STEPS[Step][0], dy = STEPS[Step][1];
		if(x + dx < 0 || y + dy < 0 || x + dx >= m_Width || y + dy >= m_Height)
			return -1;
		int To = (y + dy) * m_Width + x + dx;
		if(m_Tiles[To] != ARENA_TILE_EMPTY && !(ToSpike && SpikePoints(m_Tiles[To])))
			return -1;
		if(dx && dy && (m_Tiles[y * m_Width + x + dx] != ARENA_TILE_EMPTY || m_Tiles[(y + dy) * m_Width + x] != ARENA_TILE_EMPTY))
			return -1;
		return To;
	}

	void FindSpikes(int PointCost, std::vector<SpikeInfo> &vOut) const
	{
		int Size = m_Width * m_Height;
		std::vector<int> vCost(Size, UNREACHABLE), vNext(Size);
		typedef std::pair<int, int> Entry;
		std::priority_queue<Entry, std::vector<Entry>, std::greater<Entry>> Queue;
		for(int i = 0; i < Size; i++)
		{
			vNext[i] = i;
			if(int Points = SpikePoints(m_Tiles[i]))
				Queue.push({vCost[i] = (10 - Points) * PointCost, i});
		}
		while(!Queue.empty())
		{
			auto [Cost, i] = Queue.top();
			Queue.pop();
			if(Cost != vCost[i])
				continue;
			for(int s = 0; s < 8; s++)
			{
				// From tile p one step in direction s leads to tile i.
				int p = i - STEPS[s][1] * m_Width - STEPS[s][0];
				int x = i % m_Width - STEPS[s][0], y = i / m_Width - STEPS[s][1];
				if(x < 0 || y < 0 || x >= m_Width || y >= m_Height || m_Tiles[p] != ARENA_TILE_EMPTY || Neighbor(p, s, true) != i)
					continue;
				int Next = Cost + (s < 4 ? 10 : 14);
				if(Next < vCost[p])
				{
					vCost[p] = Next;
					Queue.push({Next, p});
				}
			}
		}
		for(int i = 0; i < Size; i++)
		{
			int Best = UNREACHABLE;
			for(int s = 0; s < 8 && m_Tiles[i] == ARENA_TILE_EMPTY; s++)
			{
				int To = Neighbor(i, s, true);
				if(To >= 0 && vCost[To] + (s < 4 ? 10 : 14) < Best)
				{
					Best = vCost[To] + (s < 4 ? 10 : 14);
					vNext[i] = To;
				}
			}
		}
		vOut.resize(Size);
		for(int i = 0; i < Size; i++)
		{
			int Ahead = i, End = i;
			for(int n = 0; n < PATH_STEPS; n++)
				Ahead = vNext[Ahead];
			while(vNext[End] != End)
				End = vNext[End];
			int Points = SpikePoints(m_Tiles[End]);
			int Length = Points ? vCost[i] - (10 - Points) * PointCost : UNREACHABLE;
			Vec a = Center(i), b = Center(Ahead);
			float d = distance(a, b) + 1e-3f;
			vOut[i] = {std::min(Length / 300.0f, 3.0f), (b.x - a.x) / d, (b.y - a.y) / d, Points / 10.0f};
		}
	}

	// For each empty tile, the tile nearest to the center of its block that is connected to it in the block.
	void FindGoals()
	{
		int Size = m_Width * m_Height;
		std::vector<int> vKey(Size, UNREACHABLE);
		auto InBlock = [&](int i) { return i / m_Width % GOAL_BLOCK * GOAL_BLOCK + i % m_Width % GOAL_BLOCK; };
		for(int i = 0; i < Size; i++)
			if(m_Tiles[i] == ARENA_TILE_EMPTY)
			{
				int x = 2 * (i % m_Width % GOAL_BLOCK) - GOAL_BLOCK + 1, y = 2 * (i / m_Width % GOAL_BLOCK) - GOAL_BLOCK + 1;
				vKey[i] = (x * x + y * y) * GOAL_BLOCK * GOAL_BLOCK + InBlock(i);
			}
		for(int n = 0; n < GOAL_BLOCK * GOAL_BLOCK; n++)
		{
			std::vector<int> vOld = vKey;
			for(int i = 0; i < Size; i++)
			{
				if(m_Tiles[i] != ARENA_TILE_EMPTY)
					continue;
				int x = i % m_Width, y = i / m_Width;
				if(x % GOAL_BLOCK > 0)
					vKey[i] = std::min(vKey[i], vOld[i - 1]);
				if(x % GOAL_BLOCK < GOAL_BLOCK - 1 && x + 1 < m_Width)
					vKey[i] = std::min(vKey[i], vOld[i + 1]);
				if(y % GOAL_BLOCK > 0)
					vKey[i] = std::min(vKey[i], vOld[i - m_Width]);
				if(y % GOAL_BLOCK < GOAL_BLOCK - 1 && y + 1 < m_Height)
					vKey[i] = std::min(vKey[i], vOld[i + m_Width]);
			}
		}
		m_Goal.assign(Size, -1);
		for(int i = 0; i < Size; i++)
			if(m_Tiles[i] == ARENA_TILE_EMPTY)
			{
				int Cell = vKey[i] % (GOAL_BLOCK * GOAL_BLOCK);
				m_Goal[i] = i - InBlock(i) / GOAL_BLOCK * m_Width - InBlock(i) % GOAL_BLOCK + Cell / GOAL_BLOCK * m_Width + Cell % GOAL_BLOCK;
			}
	}
};
