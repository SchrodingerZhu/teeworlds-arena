// Observation and action coding of the learned policy. Both sides see the map
// mirrored so that their own flag stand is always on the left.
#include "policy.h"

#include <algorithm>
#include <cmath>

namespace {

const int GRID_RADIUS_X = 12;
const int GRID_RADIUS_Y = 9;
const int NUM_ANGLES = 32;
const int MAX_MATES = 3;
const int MAX_ENEMIES = 4;
const int MAX_SHOTS = 6;
const int NUM_GOALS = 9;
const float PI = 3.14159265358979f;

const int SELF_SIZE = 4 + 4 + ARENA_NUM_WEAPONS * 3 + 4 + 4 + 2 + 2 + 7;
const int GOAL_SIZE = 7;
const int OTHER_SIZE = 12 + ARENA_NUM_WEAPONS;
const int SHOT_SIZE = 6;
const int GRID_SIZE = (GRID_RADIUS_X * 2 + 1) * (GRID_RADIUS_Y * 2 + 1);
const int ROUTE_SIZE = 8;
const int ROUTES_SIZE = 2 + ArenaMap::NUM_DETOURS * ROUTE_SIZE;
// A coarse view of the wider area. Each cell covers several tiles.
const int AREA_CELL = 5;
const int AREA_RADIUS_X = 7;
const int AREA_RADIUS_Y = 5;
const int AREA_SIZE = (AREA_RADIUS_X * 2 + 1) * (AREA_RADIUS_Y * 2 + 1);
const int OBSERVATION_SIZE = SELF_SIZE + NUM_GOALS * GOAL_SIZE + (MAX_MATES + MAX_ENEMIES) * OTHER_SIZE + MAX_SHOTS * SHOT_SIZE + GRID_SIZE + ROUTES_SIZE + AREA_SIZE;

const int VIEW_PLAYERS = 4; // of each team
const int VIEW_PLAYER_SIZE = 14 + ARENA_NUM_WEAPONS * 2;
const int VIEW_FLAG_SIZE = 7;
const int TEAM_VIEW_SIZE = VIEW_PLAYERS * 2 * VIEW_PLAYER_SIZE + 2 * VIEW_FLAG_SIZE + 3;

enum
{
	HEAD_DIRECTION,
	HEAD_JUMP,
	HEAD_HOOK,
	HEAD_FIRE,
	HEAD_WEAPON,
	HEAD_AIM, // fixed angles, then the nearest enemies, then the boost
	NUM_HEADS
};
const int HEAD_SIZES[NUM_HEADS] = {3, 2, 2, 2, 6, NUM_ANGLES + MAX_ENEMIES + 1};
const int AIM_BOOST = NUM_ANGLES + MAX_ENEMIES;

float Clip(float v, float Limit) { return std::clamp(v, -Limit, Limit); }

bool Mirrored(const ArenaState *pState, int Team)
{
	return pState->flags[Team].stand_x > pState->flags[Team ^ 1].stand_x;
}

// Other living players, nearest first.
int SortByDistance(const ArenaState *pState, const ArenaPlayer &Me, bool Enemies, const ArenaPlayer **ppOut)
{
	int n = 0;
	for(int i = 0; i < pState->num_players; i++)
	{
		const ArenaPlayer &p = pState->players[i];
		if(p.alive && p.id != Me.id && (p.team != Me.team) == Enemies)
			ppOut[n++] = &p;
	}
	auto Range = [&](const ArenaPlayer *p) { return std::hypot(p->x - Me.x, p->y - Me.y); };
	std::sort(ppOut, ppOut + n, [&](const ArenaPlayer *a, const ArenaPlayer *b) { return Range(a) < Range(b); });
	return n;
}

class CWriter
{
	float *m_p;

public:
	explicit CWriter(float *p) : m_p(p) {}
	void Put(float v) { *m_p++ = v; }
	void OneHot(int Index, int Size)
	{
		for(int i = 0; i < Size; i++)
			Put(i == Index);
	}
	void Zero(int n)
	{
		for(int i = 0; i < n; i++)
			Put(0);
	}
};

// Direction in which a shot meets a target that moves in a straight line.
void AimAt(const ArenaPlayer &Me, const ArenaPlayer &Target, float *pX, float *pY)
{
	float Speed = 0, Curvature = 0;
	switch(Me.weapon)
	{
	case ARENA_WEAPON_GUN: Speed = 2200; Curvature = 1.25f; break;
	case ARENA_WEAPON_SHOTGUN: Speed = 2750; Curvature = 1.25f; break;
	case ARENA_WEAPON_GRENADE: Speed = 1000; Curvature = 7.0f; break;
	}
	float dx = Target.x - Me.x, dy = Target.y - Me.y;
	*pX = dx;
	*pY = dy;
	if(Speed == 0)
		return;
	float Time = std::hypot(dx, dy) / Speed;
	for(int i = 0; i < 3; i++)
	{
		float Travel = Speed * Time;
		*pX = dx + Target.vx * Time * 50.0f;
		*pY = dy + Target.vy * Time * 50.0f - Curvature / 10000.0f * Travel * Travel;
		Time = std::min(std::hypot(*pX, *pY) / Speed, 1.0f);
	}
}

bool Carries(const ArenaState *pState, const ArenaPlayer &Me)
{
	const ArenaFlag &Flag = pState->flags[Me.team ^ 1];
	return Flag.status == ARENA_FLAG_CARRIED && Flag.carrier == Me.id;
}

// Aims at the near surface from which an explosion pushes the player along its path.
void AimBoost(ArenaMap *pMap, const ArenaState *pState, const ArenaPlayer &Me, float *pX, float *pY)
{
	const int Rays = 32;
	const float REACH = 100.0f;
	float hx, hy;
	PolicyHeading(pMap, *pState, Me.id, &hx, &hy);
	*pX = -hx;
	*pY = -hy;
	float Best = 0;
	for(int i = 0; i < Rays; i++)
	{
		float dx = std::cos(i * 2 * PI / Rays), dy = std::sin(i * 2 * PI / Rays);
		float Push = -(dx * hx + dy * hy);
		for(float r = 24; r <= REACH && Push > Best; r += 8)
			if(pMap->Solid(Me.x + dx * r, Me.y + dy * r))
			{
				// The push gets weaker with the distance.
				float Score = Push * (1 - r / (2 * REACH));
				if(Score > Best)
				{
					Best = Score;
					*pX = dx;
					*pY = dy;
				}
				break;
			}
	}
}

}

void PolicyHeading(ArenaMap *pMap, const ArenaState &State, int Player, float *pX, float *pY)
{
	const ArenaPlayer &Me = State.players[Player];
	const ArenaFlag &Own = State.flags[Me.team], &Enemy = State.flags[Me.team ^ 1];
	float x = Enemy.x, y = Enemy.y;
	if(Carries(&State, Me))
	{
		x = Own.stand_x;
		y = Own.stand_y;
	}
	else if(Enemy.status == ARENA_FLAG_CARRIED)
	{
		x = Own.x;
		y = Own.y;
	}
	float wx, wy;
	pMap->Waypoint(Me.x, Me.y, x, y, 4, &wx, &wy);
	float Length = std::max(std::hypot(wx - Me.x, wy - Me.y), 1.0f);
	*pX = (wx - Me.x) / Length;
	*pY = (wy - Me.y) / Length;
}

int arena_policy_observation_size() { return OBSERVATION_SIZE; }
int arena_policy_team_view_size() { return TEAM_VIEW_SIZE; }
int arena_policy_num_heads() { return NUM_HEADS; }
void arena_policy_head_sizes(int32_t *sizes) { std::copy(HEAD_SIZES, HEAD_SIZES + NUM_HEADS, sizes); }

void arena_policy_observe(ArenaMap *map, const ArenaState *state, int player, float *out)
{
	std::fill_n(out, OBSERVATION_SIZE, 0.0f);
	const ArenaPlayer &Me = state->players[player];
	if(!Me.alive)
		return;
	const float Side = Mirrored(state, Me.team) ? -1.0f : 1.0f;
	const ArenaFlag &OwnFlag = state->flags[Me.team];
	const ArenaFlag &EnemyFlag = state->flags[Me.team ^ 1];
	int TeamSize = state->num_players / 2;
	CWriter w(out);

	w.Put(Me.vx * Side / 15.0f);
	w.Put(Me.vy / 15.0f);
	w.Put(Me.health / 10.0f);
	w.Put(Me.armor / 10.0f);
	w.OneHot(player % TeamSize, 4);
	w.OneHot(Me.weapon, ARENA_NUM_WEAPONS);
	for(int i = 0; i < ARENA_NUM_WEAPONS; i++)
		w.Put(Me.has_weapon[i]);
	for(int i = 0; i < ARENA_NUM_WEAPONS; i++)
		w.Put(Me.ammo[i] < 0 ? 1.0f : Me.ammo[i] / 10.0f);
	w.Put(std::min(Me.reload_ticks / 25.0f, 2.0f));
	w.Put(Me.grounded);
	w.Put(Me.air_jump_used);
	w.Put(Me.hooked_player < 0 ? 0.0f : state->players[Me.hooked_player].team == Me.team ? -1.0f : 1.0f);
	w.OneHot(Me.hook_state, 4);
	bool HookOut = Me.hook_state == ARENA_HOOK_FLYING || Me.hook_state == ARENA_HOOK_ATTACHED;
	w.Put(HookOut ? (Me.hook_x - Me.x) * Side / 400.0f : 0.0f);
	w.Put(HookOut ? (Me.hook_y - Me.y) / 400.0f : 0.0f);
	float TileX = Me.x / ArenaMap::TILE, TileY = Me.y / ArenaMap::TILE;
	w.Put((TileX - std::floor(TileX) - 0.5f) * Side);
	w.Put(TileY - std::floor(TileY) - 0.5f);
	w.OneHot(OwnFlag.status, 3);
	w.OneHot(EnemyFlag.status, 3);
	w.Put(EnemyFlag.status == ARENA_FLAG_CARRIED && EnemyFlag.carrier == player);

	auto Goal = [&](bool Valid, float x, float y) {
		if(!Valid)
		{
			w.Zero(GOAL_SIZE);
			return;
		}
		float ax, ay, bx, by;
		map->Waypoint(Me.x, Me.y, x, y, 3, &ax, &ay);
		map->Waypoint(Me.x, Me.y, x, y, 9, &bx, &by);
		w.Put(1.0f);
		w.Put(std::min(map->Distance(Me.x, Me.y, x, y) / 100.0f, 2.0f));
		w.Put(Clip((ax - Me.x) * Side / 100.0f, 2.0f));
		w.Put(Clip((ay - Me.y) / 100.0f, 2.0f));
		w.Put(Clip((bx - Me.x) * Side / 300.0f, 2.0f));
		w.Put(Clip((by - Me.y) / 300.0f, 2.0f));
		w.Put(std::exp(-std::hypot(x - Me.x, y - Me.y) / 200.0f));
	};
	Goal(true, OwnFlag.stand_x, OwnFlag.stand_y);
	Goal(true, EnemyFlag.stand_x, EnemyFlag.stand_y);
	Goal(OwnFlag.status != ARENA_FLAG_AT_STAND, OwnFlag.x, OwnFlag.y);
	Goal(EnemyFlag.status != ARENA_FLAG_AT_STAND, EnemyFlag.x, EnemyFlag.y);
	// Pickup types follow the order of PickupType in arena/types.py.
	for(int Type = 0; Type < NUM_GOALS - 4; Type++)
	{
		const ArenaPickup *pBest = nullptr;
		float BestDistance = 1e9f;
		for(int i = 0; i < state->num_pickups; i++)
		{
			const ArenaPickup &p = state->pickups[i];
			if(p.type != Type || !p.available)
				continue;
			float d = map->Distance(Me.x, Me.y, p.x, p.y);
			if(d < BestDistance)
			{
				BestDistance = d;
				pBest = &p;
			}
		}
		Goal(pBest, pBest ? pBest->x : 0, pBest ? pBest->y : 0);
	}

	const ArenaPlayer *apOthers[ARENA_MAX_PLAYERS];
	for(int Enemies = 0; Enemies < 2; Enemies++)
	{
		int n = SortByDistance(state, Me, Enemies, apOthers);
		int Max = Enemies ? MAX_ENEMIES : MAX_MATES;
		for(int i = 0; i < Max; i++)
		{
			if(i >= n)
			{
				w.Zero(OTHER_SIZE);
				continue;
			}
			const ArenaPlayer &p = *apOthers[i];
			const ArenaFlag &Carried = state->flags[p.team ^ 1];
			w.Put(1.0f);
			w.Put(Clip((p.x - Me.x) * Side / 600.0f, 3.0f));
			w.Put(Clip((p.y - Me.y) / 600.0f, 3.0f));
			w.Put((p.vx - Me.vx) * Side / 15.0f);
			w.Put((p.vy - Me.vy) / 15.0f);
			w.Put(p.health / 10.0f);
			w.Put(p.armor / 10.0f);
			w.Put(p.hooked_player == player);
			w.Put(Carried.status == ARENA_FLAG_CARRIED && Carried.carrier == p.id);
			w.Put(std::min(map->Distance(Me.x, Me.y, p.x, p.y) / 100.0f, 2.0f));
			w.Put(map->LineOfSight(Me.x, Me.y, p.x, p.y));
			w.Put(std::exp(-std::hypot(p.x - Me.x, p.y - Me.y) / 100.0f));
			w.OneHot(p.weapon, ARENA_NUM_WEAPONS);
		}
	}

	const ArenaProjectile *apShots[ARENA_MAX_PROJECTILES];
	int NumShots = 0;
	for(int i = 0; i < state->num_projectiles; i++)
		if(state->projectiles[i].team != Me.team)
			apShots[NumShots++] = &state->projectiles[i];
	auto Range = [&](const ArenaProjectile *p) { return std::hypot(p->x - Me.x, p->y - Me.y); };
	int Nearest = std::min(NumShots, MAX_SHOTS);
	std::partial_sort(apShots, apShots + Nearest, apShots + NumShots, [&](const ArenaProjectile *a, const ArenaProjectile *b) { return Range(a) < Range(b); });
	for(int i = 0; i < MAX_SHOTS; i++)
	{
		if(i >= Nearest)
		{
			w.Zero(SHOT_SIZE);
			continue;
		}
		const ArenaProjectile &p = *apShots[i];
		w.Put(1.0f);
		w.Put(Clip((p.x - Me.x) * Side / 400.0f, 3.0f));
		w.Put(Clip((p.y - Me.y) / 400.0f, 3.0f));
		w.Put(p.vx * Side / 40.0f);
		w.Put(p.vy / 40.0f);
		w.Put(p.weapon == ARENA_WEAPON_GRENADE);
	}

	const float TILE_VALUES[] = {0.0f, 1.0f, -1.0f, 0.6f};
	int cx = (int)std::floor(TileX), cy = (int)std::floor(TileY);
	for(int y = -GRID_RADIUS_Y; y <= GRID_RADIUS_Y; y++)
		for(int x = -GRID_RADIUS_X; x <= GRID_RADIUS_X; x++)
			w.Put(TILE_VALUES[map->Tile(cx + (Side < 0 ? -x : x), cy + y)]);

	// Routes to the own stand for a carrier, to the enemy flag for the others.
	const bool Carrier = Carries(state, Me);
	const float gx = Carrier ? OwnFlag.stand_x : EnemyFlag.stand_x, gy = Carrier ? OwnFlag.stand_y : EnemyFlag.stand_y;
	const float Direct = map->Distance(Me.x, Me.y, gx, gy);
	int NumEnemies = SortByDistance(state, Me, true, apOthers);
	// How much sooner the player gets to a place than any enemy.
	auto Lead = [&](float x, float y) {
		float Soonest = 200.0f;
		for(int i = 0; i < NumEnemies; i++)
			Soonest = std::min(Soonest, map->Distance(apOthers[i]->x, apOthers[i]->y, x, y));
		return Clip((Soonest - map->Distance(Me.x, Me.y, x, y)) / 50.0f, 2.0f);
	};
	// How far the nearest enemy is from a place.
	auto Room = [&](float x, float y) {
		float Nearest = 1200.0f;
		for(int i = 0; i < NumEnemies; i++)
			Nearest = std::min(Nearest, std::hypot(apOthers[i]->x - x, apOthers[i]->y - y));
		return Nearest / 600.0f;
	};
	float ax, ay, bx, by;
	map->Waypoint(Me.x, Me.y, gx, gy, 9, &bx, &by);
	w.Put(Lead(gx, gy));
	w.Put(Room(bx, by));
	for(int Detour : map->Detours(OwnFlag.stand_x, OwnFlag.stand_y, EnemyFlag.stand_x, EnemyFlag.stand_y))
	{
		float x = Detour < 0 ? 0 : map->CenterX(Detour), y = Detour < 0 ? 0 : map->CenterY(Detour);
		// A detour that the player has passed leads back.
		if(Detour < 0 || map->Distance(x, y, gx, gy) > Direct - 3)
		{
			w.Zero(ROUTE_SIZE);
			continue;
		}
		map->Waypoint(Me.x, Me.y, x, y, 3, &ax, &ay);
		map->Waypoint(Me.x, Me.y, x, y, 9, &bx, &by);
		w.Put(1.0f);
		w.Put(std::min((map->Distance(Me.x, Me.y, x, y) + map->Distance(x, y, gx, gy) - Direct) / 50.0f, 3.0f));
		w.Put(Clip((ax - Me.x) * Side / 100.0f, 2.0f));
		w.Put(Clip((ay - Me.y) / 100.0f, 2.0f));
		w.Put(Clip((bx - Me.x) * Side / 300.0f, 2.0f));
		w.Put(Clip((by - Me.y) / 300.0f, 2.0f));
		w.Put(Lead(x, y));
		w.Put(Room(bx, by));
	}

	const int Half = AREA_CELL / 2;
	for(int y = -AREA_RADIUS_Y; y <= AREA_RADIUS_Y; y++)
		for(int x = -AREA_RADIUS_X; x <= AREA_RADIUS_X; x++)
		{
			float Sum = 0;
			for(int dy = -Half; dy <= Half; dy++)
				for(int dx = -Half; dx <= Half; dx++)
				{
					int Column = x * AREA_CELL + dx;
					Sum += TILE_VALUES[map->Tile(cx + (Side < 0 ? -Column : Column), cy + y * AREA_CELL + dy)];
				}
			w.Put(Sum / (AREA_CELL * AREA_CELL));
		}
}

void arena_policy_team_view(ArenaMap *map, const ArenaState *state, int player, float *out)
{
	const int Team = state->players[player].team;
	const int TeamSize = state->num_players / 2;
	const float Side = Mirrored(state, Team) ? -1.0f : 1.0f;
	const ArenaFlag &Own = state->flags[Team], &Enemy = state->flags[Team ^ 1];
	const float CenterX = (Own.stand_x + Enemy.stand_x) / 2, CenterY = (Own.stand_y + Enemy.stand_y) / 2;
	CWriter w(out);

	auto Position = [&](float x, float y) {
		w.Put((x - CenterX) * Side / 1500.0f);
		w.Put((y - CenterY) / 1000.0f);
	};
	auto Path = [&](float x, float y, float gx, float gy) { w.Put(std::min(map->Distance(x, y, gx, gy) / 100.0f, 2.0f)); };

	for(int Other = 0; Other < 2; Other++)
	{
		int First = (Other ? Team ^ 1 : Team) * TeamSize;
		for(int i = 0; i < VIEW_PLAYERS; i++)
		{
			// The own team starts with `player`.
			int Index = First + (Other ? i : (player % TeamSize + i) % TeamSize);
			if(i >= TeamSize || !state->players[Index].alive)
			{
				w.Put(i < TeamSize);
				w.Zero(VIEW_PLAYER_SIZE - 1);
				continue;
			}
			const ArenaPlayer &p = state->players[Index];
			const ArenaFlag &Target = state->flags[p.team ^ 1];
			w.Put(1.0f);
			w.Put(1.0f);
			Position(p.x, p.y);
			w.Put(p.vx * Side / 15.0f);
			w.Put(p.vy / 15.0f);
			w.Put(p.health / 10.0f);
			w.Put(p.armor / 10.0f);
			w.Put(std::min(p.reload_ticks / 25.0f, 2.0f));
			w.Put(Target.status == ARENA_FLAG_CARRIED && Target.carrier == p.id);
			Path(p.x, p.y, Own.stand_x, Own.stand_y);
			Path(p.x, p.y, Enemy.stand_x, Enemy.stand_y);
			Path(p.x, p.y, Own.x, Own.y);
			Path(p.x, p.y, Enemy.x, Enemy.y);
			w.OneHot(p.weapon, ARENA_NUM_WEAPONS);
			for(int k = 0; k < ARENA_NUM_WEAPONS; k++)
				w.Put(p.ammo[k] < 0 ? 1.0f : p.ammo[k] / 10.0f);
		}
	}
	for(const ArenaFlag *pFlag : {&Own, &Enemy})
	{
		const ArenaFlag &Home = pFlag == &Own ? Enemy : Own;
		w.OneHot(pFlag->status, 3);
		Position(pFlag->x, pFlag->y);
		Path(pFlag->x, pFlag->y, Home.stand_x, Home.stand_y);
		w.Put(pFlag->return_ticks / 1500.0f);
	}
	w.Put(TeamSize / 4.0f);
	Path(Own.stand_x, Own.stand_y, Enemy.stand_x, Enemy.stand_y);
	w.Put(state->players[player].alive);
}

void arena_policy_decode(ArenaMap *map, const ArenaState *state, int player, const int32_t *action, ArenaInput *input)
{
	const ArenaPlayer &Me = state->players[player];
	const float Side = Mirrored(state, Me.team) ? -1.0f : 1.0f;
	input->direction = (action[HEAD_DIRECTION] - 1) * (int)Side;
	input->jump = action[HEAD_JUMP];
	input->hook = action[HEAD_HOOK];
	input->fire = action[HEAD_FIRE];
	input->weapon = action[HEAD_WEAPON];

	int Aim = action[HEAD_AIM];
	if(Aim == AIM_BOOST)
	{
		AimBoost(map, state, Me, &input->aim_x, &input->aim_y);
		return;
	}
	if(Aim >= NUM_ANGLES)
	{
		const ArenaPlayer *apEnemies[ARENA_MAX_PLAYERS];
		int n = SortByDistance(state, Me, true, apEnemies);
		if(n > 0)
		{
			AimAt(Me, *apEnemies[std::min(Aim - NUM_ANGLES, n - 1)], &input->aim_x, &input->aim_y);
			return;
		}
		Aim = 0;
	}
	float Angle = Aim * 2.0f * PI / NUM_ANGLES;
	input->aim_x = std::cos(Angle) * Side;
	input->aim_y = std::sin(Angle);
}
