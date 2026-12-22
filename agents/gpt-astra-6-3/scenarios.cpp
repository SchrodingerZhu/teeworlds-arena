// Used only by offline training and physics tests.
#include "match.h"

extern "C" void start(ArenaMatch *game, int player, float x, float y, int armor, int weapon, int flag)
{
	game->m_Access.Place(player, x, y, 10, armor, weapon);
	if(flag)
		game->m_Access.GiveFlag(player);
}
