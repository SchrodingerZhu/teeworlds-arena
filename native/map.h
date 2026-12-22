#pragma once
#include "arena.h"

#include <atomic>
#include <memory>
#include <mutex>
#include <string>
#include <vector>

class IStorage;

IStorage *CreateDataStorage(const char *data_dir, const char *run_dir);
// Holds one file in memory. The engine keeps map files open, and a training run
// has more matches than a process may have open files.
IStorage *CreateMemoryStorage(const std::vector<char> &File);

struct ArenaMap
{
	static constexpr float TILE = 32.0f;
	static constexpr uint16_t UNREACHABLE = 0xffff;
	static constexpr float COST_PER_TILE = 10.0f;

	std::string m_Name;
	int m_Width = 0;
	int m_Height = 0;
	std::vector<char> m_File;
	std::vector<uint8_t> m_Tiles;

	uint8_t Tile(int x, int y) const;
	bool Solid(float x, float y) const;
	bool Free(int Index) const { return m_Tiles[Index] == ARENA_TILE_EMPTY; }

	// Path length in tiles, or a large value when there is no path.
	float Distance(float x0, float y0, float x1, float y1);
	// Point on the path `Steps` tiles ahead.
	bool Waypoint(float x0, float y0, float x1, float y1, int Steps, float *x, float *y);
	bool LineOfSight(float x0, float y0, float x1, float y1) const;

	// Path cost from every tile to `Target`, computed on first use.
	const uint16_t *Field(int Target);
	int NearestFree(float x, float y) const;

	void Init();

private:
	std::vector<int32_t> m_NearestFree;
	std::vector<uint8_t> m_NextToSolid;
	std::unique_ptr<std::atomic<uint16_t *>[]> m_pFields;
	std::mutex m_FieldLock;
};
