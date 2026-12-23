#include "../common/map.h"
#include "arena.h"

#include <engine/map.h>
#include <engine/storage.h>

#include <game/collision.h>
#include <game/layers.h>
#include <game/mapitems.h>
#include <game/mapitems_insta.h>

#include <map>
#include <mutex>
#include <string>

static uint8_t TileFromMap(int Index)
{
	switch(Index)
	{
	case TILE_SOLID: return ARENA_TILE_SOLID;
	case TILE_DEATH: return ARENA_TILE_DEATH;
	case TILE_NOHOOK: return ARENA_TILE_UNHOOKABLE;
	case TILE_FNG_SPIKE_NORMAL: return ARENA_TILE_SPIKE;
	case TILE_FNG_SPIKE_GOLD: return ARENA_TILE_GOLD_SPIKE;
	case TILE_FNG_SPIKE_GREEN: return ARENA_TILE_GREEN_SPIKE;
	case TILE_FNG_SPIKE_PURPLE: return ARENA_TILE_PURPLE_SPIKE;
	case TILE_FNG_SPIKE_RED:
	case TILE_FNG_SPIKE_BLUE: return ARENA_TILE_TEAM_SPIKE;
	default: return ARENA_TILE_EMPTY;
	}
}

ArenaMap *arena_map_load(const char *data_dir, const char *name)
{
	static std::mutex s_Lock;
	static std::map<std::pair<std::string, std::string>, ArenaMap *> s_Maps;
	std::lock_guard<std::mutex> Lock(s_Lock);
	ArenaMap *&pCached = s_Maps[{data_dir, name}];
	if(pCached)
		return pCached;

	std::unique_ptr<IStorage> pStorage = CreateLocalStorage();
	std::unique_ptr<IMap> pFile = CreateMap();
	std::string Path = std::string(data_dir) + "/maps/" + name + ".map";
	if(!pFile->Load(pStorage.get(), Path.c_str(), IStorage::TYPE_ABSOLUTE))
		return nullptr;
	CLayers Layers;
	Layers.Init(pFile.get(), true, false);
	const CMapItemLayerTilemap *pLayer = Layers.GameLayer();
	const CTile *pTiles = static_cast<CTile *>(pFile->GetData(pLayer->m_Data));
	std::vector<uint8_t> vTiles;
	for(int i = 0; i < pLayer->m_Width * pLayer->m_Height; i++)
		vTiles.push_back(TileFromMap(pTiles[i].m_Index));
	pCached = new ArenaMap(pLayer->m_Width, pLayer->m_Height, std::move(vTiles));
	return pCached;
}
