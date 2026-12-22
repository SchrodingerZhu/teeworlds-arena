#include "map.h"

#include <engine/kernel.h>
#include <engine/map.h>
#include <engine/storage.h>
#include <game/collision.h>
#include <game/layers.h>
#include <game/mapitems.h>

#include <algorithm>
#include <cmath>
#include <map>
#include <mutex>
#include <queue>

namespace {

struct Step
{
	int dx, dy, Cost;
};

// Moving up needs a jump or the hook, so it costs more than moving down.
const Step STEPS[] = {
	{1, 0, 10}, {-1, 0, 10}, {0, 1, 9}, {0, -1, 13},
	{1, 1, 14}, {-1, 1, 14}, {1, -1, 17}, {-1, -1, 17}};
const int OPEN_AIR_COST = 4;

}

uint8_t ArenaMap::Tile(int x, int y) const
{
	x = std::clamp(x, 0, m_Width - 1);
	y = std::clamp(y, 0, m_Height - 1);
	return m_Tiles[y * m_Width + x];
}

bool ArenaMap::Solid(float x, float y) const
{
	uint8_t t = Tile((int)std::floor(x / TILE), (int)std::floor(y / TILE));
	return t == ARENA_TILE_SOLID || t == ARENA_TILE_UNHOOKABLE;
}

void ArenaMap::Init()
{
	int Size = m_Width * m_Height;
	m_pFields = std::make_unique<std::atomic<uint16_t *>[]>(Size);
	for(int i = 0; i < Size; i++)
		m_pFields[i] = nullptr;

	m_NextToSolid.assign(Size, 0);
	for(int y = 0; y < m_Height; y++)
		for(int x = 0; x < m_Width; x++)
			for(int dy = -2; dy <= 2; dy++)
				for(int dx = -2; dx <= 2; dx++)
				{
					uint8_t t = Tile(x + dx, y + dy);
					if(t == ARENA_TILE_SOLID || t == ARENA_TILE_UNHOOKABLE)
						m_NextToSolid[y * m_Width + x] = 1;
				}

	m_NearestFree.assign(Size, -1);
	std::queue<int> Queue;
	for(int i = 0; i < Size; i++)
		if(Free(i))
		{
			m_NearestFree[i] = i;
			Queue.push(i);
		}
	while(!Queue.empty())
	{
		int i = Queue.front();
		Queue.pop();
		for(const Step &s : STEPS)
		{
			int x = i % m_Width + s.dx, y = i / m_Width + s.dy;
			if(x < 0 || y < 0 || x >= m_Width || y >= m_Height || m_NearestFree[y * m_Width + x] >= 0)
				continue;
			m_NearestFree[y * m_Width + x] = m_NearestFree[i];
			Queue.push(y * m_Width + x);
		}
	}
}

int ArenaMap::NearestFree(float x, float y) const
{
	int tx = std::clamp((int)std::floor(x / TILE), 0, m_Width - 1);
	int ty = std::clamp((int)std::floor(y / TILE), 0, m_Height - 1);
	return m_NearestFree[ty * m_Width + tx];
}

const uint16_t *ArenaMap::Field(int Target)
{
	uint16_t *pField = m_pFields[Target].load(std::memory_order_acquire);
	if(pField)
		return pField;

	pField = new uint16_t[m_Width * m_Height];
	std::fill_n(pField, m_Width * m_Height, UNREACHABLE);
	typedef std::pair<int, int> Entry;
	std::priority_queue<Entry, std::vector<Entry>, std::greater<Entry>> Queue;
	pField[Target] = 0;
	Queue.push({0, Target});
	while(!Queue.empty())
	{
		auto [Cost, i] = Queue.top();
		Queue.pop();
		if(Cost != pField[i])
			continue;
		int x = i % m_Width, y = i / m_Width;
		// The search runs from the target, so each step is taken backwards.
		for(const Step &s : STEPS)
		{
			int px = x - s.dx, py = y - s.dy;
			if(px < 0 || py < 0 || px >= m_Width || py >= m_Height)
				continue;
			int p = py * m_Width + px;
			if(!Free(p) || (s.dx && s.dy && (!Free(y * m_Width + px) || !Free(py * m_Width + x))))
				continue;
			int Next = Cost + s.Cost + (m_NextToSolid[p] ? 0 : OPEN_AIR_COST);
			if(Next < pField[p])
			{
				pField[p] = Next;
				Queue.push({Next, p});
			}
		}
	}

	// Another thread can finish the same field first. Then its copy is used.
	uint16_t *pFirst = nullptr;
	if(m_pFields[Target].compare_exchange_strong(pFirst, pField, std::memory_order_acq_rel))
		return pField;
	delete[] pField;
	return pFirst;
}

float ArenaMap::Distance(float x0, float y0, float x1, float y1)
{
	int From = NearestFree(x0, y0), To = NearestFree(x1, y1);
	if(From < 0 || To < 0)
		return UNREACHABLE / COST_PER_TILE;
	return Field(To)[From] / COST_PER_TILE;
}

bool ArenaMap::Waypoint(float x0, float y0, float x1, float y1, int Steps, float *x, float *y)
{
	*x = x1;
	*y = y1;
	int i = NearestFree(x0, y0), To = NearestFree(x1, y1);
	if(i < 0 || To < 0)
		return false;
	const uint16_t *pField = Field(To);
	if(pField[i] == UNREACHABLE)
		return false;
	for(int n = 0; n < Steps && i != To; n++)
	{
		int Best = -1, BestCost = 1 << 30;
		int tx = i % m_Width, ty = i / m_Width;
		for(const Step &s : STEPS)
		{
			int nx = tx + s.dx, ny = ty + s.dy;
			if(nx < 0 || ny < 0 || nx >= m_Width || ny >= m_Height)
				continue;
			int j = ny * m_Width + nx;
			if(!Free(j) || (s.dx && s.dy && (!Free(ty * m_Width + nx) || !Free(ny * m_Width + tx))))
				continue;
			if(pField[j] != UNREACHABLE && pField[j] + s.Cost < BestCost)
			{
				Best = j;
				BestCost = pField[j] + s.Cost;
			}
		}
		if(Best < 0)
			return false;
		i = Best;
	}
	if(i != To)
	{
		*x = (i % m_Width + 0.5f) * TILE;
		*y = (i / m_Width + 0.5f) * TILE;
	}
	return true;
}

const std::array<int, ArenaMap::NUM_DETOURS> &ArenaMap::Detours(float x0, float y0, float x1, float y1)
{
	std::call_once(m_DetoursOnce, [&] {
		m_aDetours.fill(-1);
		int From = NearestFree(x0, y0), To = NearestFree(x1, y1);
		if(From < 0 || To < 0)
			return;
		const uint16_t *pFrom = Field(From), *pTo = Field(To);
		const float Direct = pTo[From];
		const float MIN_GAIN = 4 * COST_PER_TILE, MAX_LENGTH = 1.8f * Direct, NEAR_STAND = 0.15f * Direct;

		// Path cost from each tile to the nearest route found so far.
		std::vector<uint16_t> aToRoutes(m_Tiles.size(), UNREACHABLE);
		auto AddRoute = [&](int Start, int End) {
			for(int i = Start;;)
			{
				const uint16_t *pField = Field(i);
				for(size_t k = 0; k < aToRoutes.size(); k++)
					aToRoutes[k] = std::min(aToRoutes[k], pField[k]);
				float x, y;
				if(i == End || !Waypoint(CenterX(i), CenterY(i), CenterX(End), CenterY(End), 6, &x, &y))
					break;
				i = NearestFree(x, y);
			}
		};
		AddRoute(From, To);
		for(int &Detour : m_aDetours)
		{
			float BestGain = MIN_GAIN;
			for(size_t i = 0; i < m_Tiles.size(); i++)
			{
				if(pFrom[i] == UNREACHABLE || pTo[i] == UNREACHABLE || pFrom[i] < NEAR_STAND || pTo[i] < NEAR_STAND)
					continue;
				float Length = (float)pFrom[i] + pTo[i];
				// In a dead end, the way in and out takes away the whole gain.
				float Gain = aToRoutes[i] - (Length - Direct) / 2;
				if(Length <= MAX_LENGTH && Gain > BestGain)
				{
					BestGain = Gain;
					Detour = i;
				}
			}
			if(Detour < 0)
				break;
			AddRoute(From, Detour);
			AddRoute(Detour, To);
		}
	});
	return m_aDetours;
}

bool ArenaMap::LineOfSight(float x0, float y0, float x1, float y1) const
{
	float Length = std::hypot(x1 - x0, y1 - y0);
	int Samples = (int)(Length / 8.0f) + 1;
	for(int i = 0; i <= Samples; i++)
	{
		float a = i / (float)Samples;
		if(Solid(x0 + (x1 - x0) * a, y0 + (y1 - y0) * a))
			return false;
	}
	return true;
}

int arena_state_size() { return sizeof(ArenaState); }

ArenaMap *arena_map_load(const char *data_dir, const char *name)
{
	static std::mutex s_Lock;
	static std::map<std::pair<std::string, std::string>, ArenaMap *> s_Maps;
	std::lock_guard<std::mutex> Lock(s_Lock);
	ArenaMap *&pCached = s_Maps[{data_dir, name}];
	if(pCached)
		return pCached;

	std::unique_ptr<IKernel> pKernel(IKernel::Create());
	std::unique_ptr<IStorage> pStorage(CreateDataStorage(data_dir, nullptr));
	std::unique_ptr<IEngineMap> pEngineMap(CreateEngineMap());
	pKernel->RegisterInterface(pStorage.get());
	pKernel->RegisterInterface(static_cast<IEngineMap *>(pEngineMap.get()));
	pKernel->RegisterInterface(static_cast<IMap *>(pEngineMap.get()));
	std::string Path = "maps/" + std::string(name) + ".map";
	if(!pEngineMap->Load(Path.c_str()))
		return nullptr;

	CLayers Layers;
	Layers.Init(pKernel.get());
	CCollision Collision;
	Collision.Init(&Layers);

	ArenaMap *pMap = new ArenaMap;
	pMap->m_Name = name;
	void *pFile;
	unsigned FileSize;
	pStorage->ReadFile(Path.c_str(), IStorage::TYPE_ALL, &pFile, &FileSize);
	pMap->m_File.assign((char *)pFile, (char *)pFile + FileSize);
	mem_free(pFile);
	pMap->m_Width = Collision.GetWidth();
	pMap->m_Height = Collision.GetHeight();
	pMap->m_Tiles.resize(pMap->m_Width * pMap->m_Height);
	for(int y = 0; y < pMap->m_Height; y++)
		for(int x = 0; x < pMap->m_Width; x++)
		{
			int Flags = Collision.GetCollisionAt(x * 32 + 16, y * 32 + 16);
			uint8_t Tile = ARENA_TILE_EMPTY;
			if(Flags & CCollision::COLFLAG_DEATH)
				Tile = ARENA_TILE_DEATH;
			else if(Flags & CCollision::COLFLAG_NOHOOK)
				Tile = ARENA_TILE_UNHOOKABLE;
			else if(Flags & CCollision::COLFLAG_SOLID)
				Tile = ARENA_TILE_SOLID;
			pMap->m_Tiles[y * pMap->m_Width + x] = Tile;
		}
	pMap->Init();
	pEngineMap->Unload();
	pCached = pMap;
	return pMap;
}

void arena_map_size(ArenaMap *map, int32_t *width, int32_t *height)
{
	*width = map->m_Width;
	*height = map->m_Height;
}

void arena_map_tiles(ArenaMap *map, uint8_t *tiles)
{
	std::copy(map->m_Tiles.begin(), map->m_Tiles.end(), tiles);
}

float arena_map_distance(ArenaMap *map, float x0, float y0, float x1, float y1)
{
	return map->Distance(x0, y0, x1, y1);
}

int arena_map_waypoint(ArenaMap *map, float x0, float y0, float x1, float y1, int steps, float *x, float *y)
{
	return map->Waypoint(x0, y0, x1, y1, steps, x, y);
}

int arena_map_line_of_sight(ArenaMap *map, float x0, float y0, float x1, float y1)
{
	return map->LineOfSight(x0, y0, x1, y1);
}
