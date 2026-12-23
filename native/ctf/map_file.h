#pragma once
#include "../common/map.h"

#include <string>
#include <vector>

class IStorage;

IStorage *CreateDataStorage(const char *data_dir, const char *run_dir);
// Holds one file in memory. The engine keeps map files open, and a training run
// has more matches than a process may have open files.
IStorage *CreateMemoryStorage(const std::vector<char> &File);

// A map with its file, which each match loads again.
struct CMapFile : ArenaMap
{
	using ArenaMap::ArenaMap;
	std::string m_Name;
	std::vector<char> m_File;
};
