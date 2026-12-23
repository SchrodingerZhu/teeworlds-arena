#pragma once
#include "arena.h"
#include "../common/map.h"

// Unit vector along the path to what the player should reach next: the own
// stand for a flag carrier, otherwise the enemy flag or the own flag.
void PolicyHeading(ArenaMap *pMap, const ArenaState &State, int Player, float *pX, float *pY);
