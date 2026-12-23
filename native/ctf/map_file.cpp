#include "map_file.h"

#include <engine/kernel.h>
#include <engine/map.h>
#include <engine/storage.h>
#include <game/collision.h>
#include <game/layers.h>
#include <game/mapitems.h>

#include <map>
#include <memory>
#include <mutex>

static std::vector<uint8_t> ReadTiles(CCollision &Collision)
{
	std::vector<uint8_t> Tiles;
	for(int y = 0; y < Collision.GetHeight(); y++)
		for(int x = 0; x < Collision.GetWidth(); x++)
		{
			int Flags = Collision.GetCollisionAt(x * 32 + 16, y * 32 + 16);
			uint8_t Tile = ARENA_TILE_EMPTY;
			if(Flags & CCollision::COLFLAG_DEATH)
				Tile = ARENA_TILE_DEATH;
			else if(Flags & CCollision::COLFLAG_NOHOOK)
				Tile = ARENA_TILE_UNHOOKABLE;
			else if(Flags & CCollision::COLFLAG_SOLID)
				Tile = ARENA_TILE_SOLID;
			Tiles.push_back(Tile);
		}
	return Tiles;
}

ArenaMap *arena_map_load(const char *data_dir, const char *name)
{
	static std::mutex s_Lock;
	static std::map<std::pair<std::string, std::string>, CMapFile *> s_Maps;
	std::lock_guard<std::mutex> Lock(s_Lock);
	CMapFile *&pCached = s_Maps[{data_dir, name}];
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
	CMapFile *pMap = new CMapFile(Collision.GetWidth(), Collision.GetHeight(), ReadTiles(Collision));
	pEngineMap->Unload();

	pMap->m_Name = name;
	void *pFile;
	unsigned FileSize;
	pStorage->ReadFile(Path.c_str(), IStorage::TYPE_ALL, &pFile, &FileSize);
	pMap->m_File.assign((char *)pFile, (char *)pFile + FileSize);
	mem_free(pFile);
	pCached = pMap;
	return pMap;
}
