// Fixed opponents for training: the rules of agents/solofng/scripted and agents/solofng/template.
#pragma once
#include "observe.h"

struct Scripted
{
	const World &m_World;
	std::vector<Vec> m_vSpikes;
	std::vector<float> m_vBonus, m_vPit;

	explicit Scripted(const World &w) : m_World(w)
	{
		int Lowest = 10;
		for(uint8_t t : w.m_Tiles)
			if(SpikePoints(t))
				Lowest = std::min(Lowest, SpikePoints(t));
		for(size_t i = 0; i < w.m_Tiles.size(); i++)
			if(int Points = SpikePoints(w.m_Tiles[i]))
			{
				m_vSpikes.push_back(w.Center(i));
				m_vBonus.push_back((Points - Lowest) * 5);
			}
		m_vPit.assign(w.m_Tiles.size(), INFINITY);
		std::vector<float> vBelow(w.m_Width, INFINITY);
		for(int y = w.m_Height - 1; y >= 0; y--)
			for(int x = 0; x < w.m_Width; x++)
			{
				int i = y * w.m_Width + x;
				vBelow[x] = w.m_Wall[i] ? INFINITY : w.m_Tiles[i] == ARENA_TILE_EMPTY ? vBelow[x] + 1 : 0;
				m_vPit[i] = vBelow[x];
			}
	}

	bool Pit(float x, float y) const { return m_vPit[m_World.Index(x, y)] < 14; }
	float Length(Vec a, Vec b) const { return arena_map_distance(m_World.m_pMap, a.x, a.y, b.x, b.y); }
	Vec Waypoint(Vec a, Vec b, int Steps) const
	{
		Vec Out;
		arena_map_waypoint(m_World.m_pMap, a.x, a.y, b.x, b.y, Steps, &Out.x, &Out.y);
		return Out;
	}
	static Vec Direction(Vec a, Vec b)
	{
		float d = distance(a, b);
		if(d == 0)
			d = 1;
		return {(b.x - a.x) / d, (b.y - a.y) / d};
	}

	bool FindAnchor(const ArenaPlayer &p, Vec Target, ArenaInput &In) const
	{
		float Travel = std::atan2(Target.y - p.y, Target.x - p.x);
		for(float Offset : {0.0f, 0.25f, -0.25f, 0.5f, -0.5f, 0.8f, -0.8f})
		{
			float dx = std::cos(Travel + Offset), dy = std::sin(Travel + Offset);
			if(dy > -0.3f)
				continue;
			for(int Reach = 64; Reach < 360; Reach += 16)
			{
				int Tile = m_World.Index(p.x + dx * Reach, p.y + dy * Reach);
				if(m_World.m_Tiles[Tile] == ARENA_TILE_SOLID && Reach > 90)
				{
					In.aim_x = dx;
					In.aim_y = dy;
					return true;
				}
				if(m_World.m_Wall[Tile])
					break;
			}
		}
		return false;
	}

	void Move(const ArenaState &s, const ArenaPlayer &p, Vec Goal, ArenaInput &In) const
	{
		Vec Here = Position(p), Near = Waypoint(Here, Goal, 2), Far = Waypoint(Here, Goal, 7);
		float dx = Near.x - p.x, dy = Near.y - p.y;
		float Margin = p.grounded && dy > 0 ? 1 : 6;
		In.direction = (dx > Margin) - (dx < -Margin);
		bool Climbing = Far.y < p.y - 40;
		bool WantsJump = dy < -20 || (p.grounded && Climbing);
		if(WantsJump && s.tick % 2 && (p.grounded || (p.vy > -2 && !p.air_jump_used)))
			In.jump = 1;
		In.aim_x = Far.x - p.x;
		In.aim_y = Far.y - p.y;
		if(p.hook_state == ARENA_HOOK_FLYING || p.hook_state == ARENA_HOOK_ATTACHED)
		{
			bool Passed = p.hook_y - p.y > -20 || distance(Here, {p.hook_x, p.hook_y}) < 60;
			bool Stuck = std::hypot(p.vx, p.vy) < 3;
			In.hook = p.hook_state == ARENA_HOOK_FLYING || (Climbing && !Passed && !Stuck);
		}
		else if(p.hook_state == ARENA_HOOK_IDLE && Climbing && FindAnchor(p, Far, In))
			In.hook = 1;
	}

	Vec ChooseSpike(Vec From) const
	{
		std::vector<std::pair<float, int>> vNear;
		for(size_t i = 0; i < m_vSpikes.size(); i++)
			vNear.push_back({distance(m_vSpikes[i], From) / TILE_SIZE - m_vBonus[i], i});
		size_t Num = std::min<size_t>(12, vNear.size());
		std::partial_sort(vNear.begin(), vNear.begin() + Num, vNear.end());
		int Best = vNear[0].second;
		float BestLength = INFINITY;
		for(size_t n = 0; n < Num; n += 3)
		{
			int i = vNear[n].second;
			float d = Length(From, m_vSpikes[i]) - m_vBonus[i];
			if(d < BestLength)
			{
				Best = i;
				BestLength = d;
			}
		}
		return m_vSpikes[Best];
	}

	void Sacrifice(const ArenaState &s, const ArenaPlayer &p, const ArenaPlayer &Victim, ArenaInput &In) const
	{
		Vec Here = Position(p), There = Position(Victim), Spike = ChooseSpike(There);
		Vec Push = distance(There, Spike) < 6 * TILE_SIZE && m_World.Sight(There, Spike) ? Direction(There, Spike) : Direction(There, Waypoint(There, Spike, 4));
		float Apart = distance(Here, There);
		Vec Aim = Direction(Here, There);
		bool Behind = Aim.x * Push.x + Aim.y * Push.y > 0.3f;
		if(Apart < 55 && Behind)
		{
			In.weapon = ARENA_WEAPON_HAMMER;
			In.fire = 1;
			In.aim_x = Aim.x;
			In.aim_y = Aim.y;
			In.direction = (Push.x > 0) - (Push.x < 0);
			return;
		}
		bool NearSpikes = Length(There, Spike) < 14;
		bool Holds = p.hooked_player == Victim.id;
		if(!Behind && !NearSpikes && (Holds || (Apart < 360 && m_World.Sight(Here, There))))
		{
			Move(s, p, Spike, In);
			In.hook = Holds || p.hook_state == ARENA_HOOK_IDLE || p.hook_state == ARENA_HOOK_FLYING;
			In.aim_x = Aim.x;
			In.aim_y = Aim.y;
			return;
		}
		Vec Start = {There.x - Push.x * 48, There.y - Push.y * 48};
		Move(s, p, NearSpikes ? Start : There, In);
		if(NearSpikes && !Behind && Apart < 96 && p.grounded)
			In.jump = s.tick % 2;
	}

	ArenaInput Act(const ArenaState &s, int Me) const
	{
		const ArenaPlayer &p = s.players[Me];
		ArenaInput In = {0, 0, 0, 0, ARENA_WEAPON_LASER, p.aim_x, p.aim_y};
		if(!p.alive || p.frozen_ticks || m_vSpikes.empty())
			return In;
		Vec Here = Position(p);
		const ArenaPlayer *pVictim = nullptr, *pNearest = nullptr, *pTarget = nullptr;
		float VictimLength = INFINITY, Nearest = INFINITY, Shot = 780;
		for(int i = 0; i < s.num_players; i++)
		{
			const ArenaPlayer &e = s.players[i];
			if(i == Me || !e.alive)
				continue;
			float d = distance(Here, Position(e));
			if(d < Nearest)
			{
				Nearest = d;
				pNearest = &e;
			}
			if(e.frozen_ticks)
			{
				float l = Length(Here, Position(e));
				if(l * 4 < e.frozen_ticks && l < VictimLength)
				{
					VictimLength = l;
					pVictim = &e;
				}
			}
			else if(d < Shot && m_World.Sight(Here, Position(e)))
			{
				Shot = d;
				pTarget = &e;
			}
		}
		if(pVictim)
			Sacrifice(s, p, *pVictim, In);
		else if(pNearest)
			Move(s, p, Position(*pNearest), In);
		if(pTarget && !p.reload_ticks[ARENA_WEAPON_LASER])
		{
			In.aim_x = pTarget->x - p.x;
			In.aim_y = pTarget->y - p.y;
			In.weapon = ARENA_WEAPON_LASER;
			In.fire = p.weapon == ARENA_WEAPON_LASER;
			if(p.hook_state == ARENA_HOOK_IDLE)
				In.hook = 0;
		}
		LeavePit(p, In);
		return In;
	}

	void LeavePit(const ArenaPlayer &p, ArenaInput &In) const
	{
		if(p.vy < 0 || !Pit(p.x, p.y))
			return;
		for(int d = 1; d < 12; d++)
			for(int Side : {-1, 1})
				if(!Pit(p.x + Side * d * TILE_SIZE, p.y))
				{
					In.direction = Side;
					In.jump = !p.air_jump_used;
					ArenaInput Hook = In;
					if(FindAnchor(p, {p.x + Side * 128, p.y - 192}, Hook) && p.hook_state != ARENA_HOOK_RETRACTED)
					{
						In = Hook;
						In.hook = 1;
						In.fire = 0;
					}
					else
						In.hook = 0;
					return;
				}
	}

	// The rules of the template: run to the nearest enemy that is not frozen, and shoot.
	ArenaInput ActSimple(const ArenaState &s, int Me) const
	{
		const ArenaPlayer &p = s.players[Me], *pEnemy = nullptr;
		float Nearest = INFINITY;
		for(int i = 0; i < s.num_players; i++)
		{
			const ArenaPlayer &e = s.players[i];
			float d = distance(Position(p), Position(e));
			if(i != Me && e.alive && !e.frozen_ticks && d < Nearest)
			{
				Nearest = d;
				pEnemy = &e;
			}
		}
		if(!p.alive || !pEnemy)
			return {};
		Vec w = Waypoint(Position(p), Position(*pEnemy), 3);
		float dx = w.x - p.x, dy = w.y - p.y, Margin = p.grounded && dy > 0 ? 1 : 8;
		return {(dx > Margin) - (dx < -Margin), dy < -16 && s.tick % 10 < 5, 0, m_World.Sight(Position(p), Position(*pEnemy)),
			ARENA_WEAPON_LASER, pEnemy->x - p.x, pEnemy->y - p.y};
	}
};
