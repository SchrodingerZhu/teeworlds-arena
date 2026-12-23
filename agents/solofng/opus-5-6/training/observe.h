// What the policy sees, and how its choices become input. features.py and shots.py contain the same calculations.
#pragma once
#include "world.h"

constexpr int DECISION_TICKS = 2;
constexpr int MAX_ENEMIES = ARENA_MAX_PLAYERS - 1;
constexpr int SELF_FEATURES = 36 + NUM_RAYS * 3;
constexpr int ENEMY_FEATURES = 46;
constexpr int NUM_PATHS = 6; // the nearest enemies for which the path is calculated

constexpr float LASER_REACH = 800;
constexpr float HIT_RADIUS = 28;
constexpr float AIM_OFFSET = 20;
constexpr int BOUNCE_TICKS = 7; // moves of the target before the second part of the laser is calculated
constexpr int BOUNCE_ENEMIES = 4;
constexpr int BOUNCE_CANDIDATES = 12;
constexpr float HAMMER_REACH = 62;
constexpr float HAMMER_NEAR = 80;
constexpr float HOOK_START = 42, HOOK_SPEED = 80, HOOK_NEAR = 600;

constexpr int NUM_HEADS = 6;
enum { HEAD_MOVE, HEAD_JUMP, HEAD_HOOK, HEAD_HAMMER, HEAD_BOUNCE, HEAD_AIM };
constexpr int HEAD_SIZE[NUM_HEADS] = {3, 2, 2, 2, 2, NUM_RAYS + MAX_ENEMIES};

// What one player remembers between ticks.
struct Memory
{
	int jump = 0, direction = 0, hook_ticks = 0;
};

struct BounceShot
{
	int target = -1;
	Vec aim = {0, 0};
	float length = 0;
};

struct Observation
{
	float self[SELF_FEATURES];
	float enemies[MAX_ENEMIES][ENEMY_FEATURES];
	uint16_t alive;    // enemies that the policy can attend to
	uint16_t hookable; // enemies that the hook can aim at
	uint8_t can_hammer, can_bounce;
	int tile;
	BounceShot bounce;
};

struct Action
{
	uint8_t heads[NUM_HEADS];
};

inline int EnemyIndex(int Player, int Slot) { return Slot + (Slot >= Player); }
inline Vec Position(const ArenaPlayer &p) { return {p.x, p.y}; }

// True when a different player is on the line before the target.
inline bool IsBlocked(const ArenaState &s, int Me, int Target, Vec Direction, float Reach)
{
	Vec a = Position(s.players[Me]);
	for(int i = 0; i < s.num_players; i++)
	{
		const ArenaPlayer &p = s.players[i];
		if(i == Me || i == Target || !p.alive)
			continue;
		float Along = (p.x - a.x) * Direction.x + (p.y - a.y) * Direction.y;
		float Beside = (p.x - a.x) * Direction.y - (p.y - a.y) * Direction.x;
		if(Along > 0 && Along < Reach && std::abs(Beside) < HIT_RADIUS + 1)
			return true;
	}
	return false;
}

// Direction of a laser that hits an enemy at once. The most dangerous enemy comes first.
inline bool DirectShot(const World &w, const ArenaState &s, int Me, Vec *pAim)
{
	struct Candidate
	{
		int player, reload;
		float distance;
	} aCandidates[MAX_ENEMIES];
	int Num = 0;
	Vec a = Position(s.players[Me]);
	for(int i = 0; i < s.num_players; i++)
	{
		const ArenaPlayer &p = s.players[i];
		if(i == Me || !p.alive || p.frozen_ticks)
			continue;
		float d = distance(a, Position(p));
		if(d < LASER_REACH + 20 && d > 1)
			aCandidates[Num++] = {i, p.reload_ticks[ARENA_WEAPON_LASER], d};
	}
	std::stable_sort(aCandidates, aCandidates + Num, [](const Candidate &x, const Candidate &y) {
		return x.reload != y.reload ? x.reload < y.reload : x.distance < y.distance;
	});
	for(int c = 0; c < Num; c++)
	{
		Vec b = Position(s.players[aCandidates[c].player]);
		float d = aCandidates[c].distance;
		Vec u = {(b.x - a.x) / d, (b.y - a.y) / d};
		for(float Offset : {0.0f, AIM_OFFSET, -AIM_OFFSET})
		{
			// The laser hits when it is this far, so a wall directly before the target does not matter.
			Vec Aim = {b.x - a.x - u.y * Offset, b.y - a.y + u.x * Offset};
			float Length = std::hypot(Aim.x, Aim.y), Reach = d - (Offset ? 16 : 25);
			if(Reach <= 0)
				Reach = 1;
			Aim = {Aim.x / Length, Aim.y / Length};
			Vec End = {a.x + Aim.x * Reach, a.y + Aim.y * Reach};
			if(w.Sight(a, End) && !IsBlocked(s, Me, aCandidates[c].player, Aim, d) && w.LaserPath(a, End))
			{
				*pAim = Aim;
				return true;
			}
		}
	}
	return false;
}

// Where a player is after some ticks, if its input stays the same.
inline Vec Predict(const World &w, const ArenaPlayer &p, int Ticks)
{
	Vec Out = {p.x, p.y};
	float sx = (p.vx > 0) - (p.vx < 0);
	for(int k = 1; k <= Ticks; k++)
	{
		float x = p.x + p.vx * k;
		if(w.Wall(x + 14 * sx, p.y))
			break;
		Out.x = x;
	}
	if(p.grounded)
		return Out;
	for(int k = 1; k <= Ticks; k++)
	{
		float Fall = p.vy * k + 0.25f * k * (k + 1);
		if(w.Wall(Out.x, p.y + Fall + (Fall > 0 ? 14 : -14)))
			break;
		Out.y = p.y + Fall;
	}
	return Out;
}

// A laser that hits an enemy after one reflection from a wall. The laser needs some ticks for that.
inline BounceShot FindBounce(const World &w, const ArenaState &s, int Me)
{
	struct Near
	{
		int player;
		float distance;
	} aNear[MAX_ENEMIES];
	int NumNear = 0;
	Vec a = Position(s.players[Me]);
	for(int i = 0; i < s.num_players; i++)
	{
		const ArenaPlayer &p = s.players[i];
		float d = distance(a, Position(p));
		if(i != Me && p.alive && !p.frozen_ticks && d < LASER_REACH - 40)
			aNear[NumNear++] = {i, d};
	}
	std::stable_sort(aNear, aNear + NumNear, [](const Near &x, const Near &y) { return x.distance < y.distance; });

	struct Candidate
	{
		int player;
		Vec wall, target;
		float length;
	};
	std::vector<Candidate> vCandidates;
	int cx = (int)std::floor(a.x / TILE_SIZE), cy = (int)std::floor(a.y / TILE_SIZE);
	constexpr int SPAN = 24;
	for(int n = 0; n < std::min(NumNear, BOUNCE_ENEMIES); n++)
	{
		Vec b = Predict(w, s.players[aNear[n].player], BOUNCE_TICKS);
		// A wall tile at `Line` with its surface towards the player, for rows (Axis 0) and for columns (Axis 1).
		for(int Axis = 0; Axis < 2; Axis++)
			for(int Line = (Axis ? cx : cy) - SPAN; Line <= (Axis ? cx : cy) + SPAN; Line++)
			{
				float a0 = Axis ? a.x : a.y, a1 = Axis ? a.y : a.x, b0 = Axis ? b.x : b.y, b1 = Axis ? b.y : b.x;
				int Side = Line > (Axis ? cx : cy) ? 1 : -1; // 1 when the wall is below or to the right
				float Plane = Side > 0 ? Line * TILE_SIZE - 0.75f : (Line + 1) * TILE_SIZE - 0.25f;
				if(Line == (Axis ? cx : cy) || (Plane - a0) * Side < 20 || (Plane - b0) * Side < 4)
					continue;
				float Mirrored = 2 * Plane - b0;
				float Length = std::hypot(Mirrored - a0, b1 - a1);
				if(Length > LASER_REACH - 10)
					continue;
				float Hit = a1 + (b1 - a1) * (Plane - a0) / (Mirrored - a0);
				float In = Line * TILE_SIZE + 16, Out = In - Side * TILE_SIZE;
				if(!(Axis ? w.Wall(In, Hit) && !w.Wall(Out, Hit) : w.Wall(Hit, In) && !w.Wall(Hit, Out)))
					continue;
				float Before = Plane - Side * 1.5f;
				vCandidates.push_back({aNear[n].player, Axis ? Vec{Before, Hit} : Vec{Hit, Before}, b, Length});
			}
	}
	std::stable_sort(vCandidates.begin(), vCandidates.end(), [](const Candidate &x, const Candidate &y) { return x.length < y.length; });
	for(int c = 0; c < std::min<int>(vCandidates.size(), BOUNCE_CANDIDATES); c++)
	{
		const Candidate &k = vCandidates[c];
		float d = distance(a, k.wall);
		Vec Aim = {(k.wall.x - a.x) / d, (k.wall.y - a.y) / d};
		if(w.Sight(a, k.wall) && w.Sight(k.wall, k.target) && !IsBlocked(s, Me, -1, Aim, d))
			return {k.player, Aim, k.length};
	}
	return {};
}

inline float Clip(float v, float Limit) { return std::clamp(v, -Limit, Limit); }

inline void Observe(const World &w, const ArenaState &s, int Me, const Memory &m, Observation &o)
{
	o = {};
	const ArenaPlayer &p = s.players[Me];
	Vec a = Position(p);
	o.tile = w.Index(p.x, p.y);
	o.bounce = {};
	Vec Unused;
	bool LaserReady = p.reload_ticks[ARENA_WEAPON_LASER] == 0;
	if(LaserReady && p.weapon == ARENA_WEAPON_LASER && !DirectShot(w, s, Me, &Unused))
		o.bounce = FindBounce(w, s, Me);
	o.can_bounce = o.bounce.target >= 0;

	struct Near
	{
		int slot;
		float distance;
	} aNear[MAX_ENEMIES];
	int NumNear = 0, NumFree = 0;
	for(int Slot = 0; Slot < s.num_players - 1; Slot++)
	{
		const ArenaPlayer &e = s.players[EnemyIndex(Me, Slot)];
		if(!e.alive)
			continue;
		o.alive |= 1 << Slot;
		NumFree += !e.frozen_ticks;
		Vec b = Position(e);
		float dx = b.x - a.x, dy = b.y - a.y, d = std::hypot(dx, dy) + 1e-3f;
		aNear[NumNear++] = {Slot, d};
		if(d < HOOK_NEAR)
			o.hookable |= 1 << Slot;
		o.can_hammer |= d < HAMMER_NEAR;

		bool Free = !e.frozen_ticks;
		bool Touched = e.last_touched_by == Me;
		bool HooksOther = e.hooked_player >= 0 && e.hooked_player != Me;
		bool HookedByOther = false;
		for(int i = 0; i < s.num_players; i++)
			HookedByOther |= i != Me && s.players[i].alive && s.players[i].hooked_player == e.id;
		float *f = o.enemies[Slot];
		auto Put = [&](float v) { *f++ = v; };
		Put(Clip(dx / 400, 3));
		Put(Clip(dy / 400, 3));
		Put(Clip(dx / 80, 1));
		Put(Clip(dy / 80, 1));
		Put(std::min(d / 800, 3.0f));
		Put(dx / d);
		Put(dy / d);
		Put(Clip((e.vx - p.vx) / 15, 3));
		Put(Clip((e.vy - p.vy) / 15, 3));
		Put(Clip(e.vx / 15, 3));
		Put(Clip(e.vy / 15, 3));
		Put(Free);
		Put(e.frozen_ticks / 500.0f);
		Put(e.reload_ticks[ARENA_WEAPON_LASER] / 40.0f);
		Put(Free && e.reload_ticks[ARENA_WEAPON_LASER] == 0);
		Put(Free && e.weapon == ARENA_WEAPON_HAMMER);
		Put(e.grounded);
		Put(e.air_jump_used);
		Put(Touched);
		Put(e.last_touched_by < 0);
		Put(p.hooked_player == e.id);
		Put(e.hooked_player == Me);
		Put(HooksOther);
		Put(HookedByOther);
		Put(e.hook_state == ARENA_HOOK_ATTACHED && e.hooked_player < 0);
		Put(o.bounce.target == e.id);
		Put(d < HAMMER_REACH);
		if(d < 1100)
		{
			Vec NextA = {a.x + 6 * p.vx, a.y + 6 * p.vy}, NextB = {b.x + 6 * e.vx, b.y + 6 * e.vy};
			Put(w.Sight(a, b));
			Put(w.Sight(NextA, NextB));
			Put(w.Sight(a, NextB));
			Put(w.Sight({a.x - 56, a.y}, b));
			Put(w.Sight({a.x + 56, a.y}, b));
			Put(w.Sight({a.x, a.y - 72}, b));
			Put(w.Sight({a.x, a.y + 56}, b));
		}
		else
			f += 7;
		int Tile = w.Index(e.x, e.y);
		for(const auto &vSpikes : w.m_aSpikes)
		{
			const SpikeInfo &i = vSpikes[Tile];
			Put(i.distance);
			Put(i.dx);
			Put(i.dy);
			Put(i.points);
		}
		// Four values for the path are at the end.
	}
	std::stable_sort(aNear, aNear + NumNear, [](const Near &x, const Near &y) { return x.distance < y.distance; });
	for(int n = 0; n < std::min(NumNear, NUM_PATHS); n++)
	{
		float Length;
		Vec Direction;
		w.Path(a, Position(s.players[EnemyIndex(Me, aNear[n].slot)]), &Length, &Direction);
		float *f = &o.enemies[aNear[n].slot][ENEMY_FEATURES - 4];
		f[0] = 1;
		f[1] = std::min(Length / 60, 3.0f);
		f[2] = Direction.x;
		f[3] = Direction.y;
	}

	float *f = o.self;
	auto Put = [&](float v) { *f++ = v; };
	Put(Clip(p.vx / 15, 3));
	Put(Clip(p.vy / 15, 3));
	Put(p.grounded);
	Put(p.air_jump_used);
	Put(m.jump);
	Put(m.direction);
	for(int i = 0; i < 4; i++)
		Put(p.hook_state == i);
	bool Hook = p.hook_state == ARENA_HOOK_FLYING || p.hook_state == ARENA_HOOK_ATTACHED;
	Put(Hook ? Clip((p.hook_x - p.x) / 380, 2) : 0);
	Put(Hook ? Clip((p.hook_y - p.y) / 380, 2) : 0);
	Put(p.hooked_player >= 0);
	Put(std::min(m.hook_ticks / 60.0f, 3.0f));
	Put(p.reload_ticks[ARENA_WEAPON_LASER] / 40.0f);
	Put(LaserReady);
	Put(p.reload_ticks[ARENA_WEAPON_HAMMER] / 16.0f);
	Put(p.weapon == ARENA_WEAPON_HAMMER);
	float ox = p.x / TILE_SIZE, oy = p.y / TILE_SIZE;
	Put(2 * (ox - std::floor(ox)) - 1);
	Put(2 * (oy - std::floor(oy)) - 1);
	for(const auto &vSpikes : w.m_aSpikes)
	{
		const SpikeInfo &i = vSpikes[o.tile];
		Put(i.distance);
		Put(i.dx);
		Put(i.dy);
		Put(i.points);
	}
	Put(s.num_players / 16.0f);
	Put(NumNear / 15.0f);
	Put(NumFree / 15.0f);
	Put(o.can_bounce);
	Put(o.bounce.length / LASER_REACH);
	Put(o.bounce.aim.x);
	Put(o.bounce.aim.y);
	Put(o.can_hammer);
	for(int r = 0; r < NUM_RAYS; r++)
	{
		float Angle = r * (float)(2 * M_PI / NUM_RAYS), dx = std::cos(Angle), dy = std::sin(Angle);
		float Wall = 1, Danger = 1;
		bool Hookable = false;
		for(int k = 1; k <= RAY_SAMPLES; k++)
		{
			int Tile = w.Index(p.x + dx * RAY_STEP * k, p.y + dy * RAY_STEP * k);
			if(w.m_Wall[Tile])
			{
				Wall = k / (float)RAY_SAMPLES;
				Hookable = w.m_Tiles[Tile] == ARENA_TILE_SOLID;
				break;
			}
			if(w.m_Danger[Tile] && Danger == 1)
				Danger = k / (float)RAY_SAMPLES;
		}
		Put(Wall);
		Put(Hookable);
		Put(Danger);
	}
}

// Input for the next tick. The laser rule decides again on every tick, the policy only on every second tick.
inline ArenaInput MakeInput(const World &w, const ArenaState &s, int Me, const Action &c, const BounceShot *pBounce)
{
	const ArenaPlayer &p = s.players[Me];
	Vec a = Position(p);
	ArenaInput In = {c.heads[HEAD_MOVE] - 1, c.heads[HEAD_JUMP], c.heads[HEAD_HOOK], 0, ARENA_WEAPON_LASER, 1, 0};
	int Aim = c.heads[HEAD_AIM];
	if(Aim < NUM_RAYS)
	{
		In.aim_x = std::cos(Aim * (float)(2 * M_PI / NUM_RAYS));
		In.aim_y = std::sin(Aim * (float)(2 * M_PI / NUM_RAYS));
	}
	else
	{
		const ArenaPlayer &e = s.players[EnemyIndex(Me, Aim - NUM_RAYS)];
		float Ticks = std::max(0.0f, distance(a, Position(e)) - HOOK_START) / HOOK_SPEED;
		In.aim_x = e.x + e.vx * Ticks - p.x;
		In.aim_y = e.y + e.vy * Ticks - p.y;
	}
	auto Fire = [&](Vec Direction) {
		In.fire = 1;
		In.aim_x = Direction.x;
		In.aim_y = Direction.y;
		if(p.hook_state == ARENA_HOOK_IDLE)
			In.hook = 0; // the hook uses the same aim, so it waits for the next tick
	};

	Vec Shot;
	if(p.reload_ticks[ARENA_WEAPON_LASER] == 0)
	{
		if(DirectShot(w, s, Me, &Shot))
		{
			if(p.weapon == ARENA_WEAPON_LASER)
				Fire(Shot);
			return In;
		}
		if(pBounce && c.heads[HEAD_BOUNCE] && p.weapon == ARENA_WEAPON_LASER)
		{
			Fire(pBounce->aim);
			return In;
		}
	}
	if(c.heads[HEAD_HAMMER])
	{
		In.weapon = ARENA_WEAPON_HAMMER;
		int Best = -1;
		float BestDistance = HAMMER_REACH;
		for(int i = 0; i < s.num_players; i++)
		{
			const ArenaPlayer &e = s.players[i];
			if(i == Me || !e.alive)
				continue;
			// A frozen player always comes before the others.
			float d = distance(a, Position(e));
			if(d < HAMMER_REACH && d - (e.frozen_ticks ? 1000 : 0) < BestDistance)
			{
				Best = i;
				BestDistance = d - (e.frozen_ticks ? 1000 : 0);
			}
		}
		if(Best >= 0 && p.weapon == ARENA_WEAPON_HAMMER && p.reload_ticks[ARENA_WEAPON_HAMMER] == 0)
			Fire({s.players[Best].x - p.x + 1e-3f, s.players[Best].y - p.y});
	}
	return In;
}
