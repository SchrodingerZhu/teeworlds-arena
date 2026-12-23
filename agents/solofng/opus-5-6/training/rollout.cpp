// Plays matches on the original server and records the steps of the learning players.
#include "actor.h"
#include "opponents.h"

#include <map>
#include <memory>
#include <string>

constexpr int NUM_ACTORS = 5; // the current policy first, and then older ones
enum { CONTROL_SCRIPTED = -1, CONTROL_SIMPLE = -2 };

struct Settings
{
	float gamma;         // for each tick
	float others_weight; // how much the mean gain of the other players counts against the reward
	float carry_reward;  // for bringing frozen players nearer to spikes
	float old_share;     // share of matches with older policies
	float scripted_share;
	float temperature;
	int num_old;
	int min_ticks, max_ticks; // length of a match
};

// Steps follow each other. `last` marks the end of a part, whose step gives only the value of the state.
struct Buffers
{
	float *self, *enemies, *log_prob, *reward, *discount;
	int32_t *tile, *map;
	uint16_t *alive, *hookable;
	uint8_t *actions, *used, *last;
};

enum
{
	STAT_TICKS, STAT_MATCHES, STAT_LEARNER_TICKS, STAT_SCORE, STAT_KILLS, STAT_DEATHS, STAT_FROZEN_TICKS, STAT_BOUNCES, STAT_BOUNCE_HITS,
	STAT_SCRIPTED_MATCHES, STAT_SCRIPTED_PLACE, STAT_OLD_MATCHES, STAT_OLD_PLACE, NUM_STATS
};

struct Step
{
	Observation o;
	Action a;
	float log_prob, reward, discount;
};

constexpr Action IDLE = {{1, 0, 0, 0, 0, 0}};

struct Seat
{
	int control = 0; // an actor, or one of the fixed opponents
	Memory memory;
	Action action = IDLE;
	BounceShot bounce;
	int bounce_tick = -1000;
	std::vector<Step> vSteps;
	float potential = 0;
};

struct Rollout
{
	std::string m_DataDir, m_RunDir;
	std::mt19937_64 m_Random;
	std::vector<std::string> m_vMapNames;
	std::vector<float> m_vMapWeights;
	std::map<int, std::unique_ptr<World>> m_Worlds;
	std::map<int, std::unique_ptr<Scripted>> m_Scripted;
	Actor m_aActors[NUM_ACTORS];
	Settings m_Settings;

	ArenaMatch *m_pMatch = nullptr;
	ArenaState m_State;
	int m_Map = 0, m_LengthTicks = 0;
	Seat m_aSeats[ARENA_MAX_PLAYERS];
	double m_aStats[NUM_STATS] = {0};

	float Uniform() { return std::uniform_real_distribution<float>(0, 1)(m_Random); }
	World &CurrentWorld() { return *m_Worlds[m_Map]; }

	void Start()
	{
		m_Map = std::discrete_distribution<int>(m_vMapWeights.begin(), m_vMapWeights.end())(m_Random);
		if(!m_Worlds[m_Map])
		{
			m_Worlds[m_Map] = std::make_unique<World>(arena_map_load(m_DataDir.c_str(), m_vMapNames[m_Map].c_str()));
			m_Scripted[m_Map] = std::make_unique<Scripted>(CurrentWorld());
		}
		for(Actor &a : m_aActors)
			a.SetWorld(&CurrentWorld());

		static const int COUNTS[] = {2, 2, 3, 4, 4, 5, 6, 8, 8, 10, 12, 16, 16};
		int Players = COUNTS[m_Random() % std::size(COUNTS)];
		m_LengthTicks = m_Settings.min_ticks + m_Random() % (m_Settings.max_ticks - m_Settings.min_ticks + 1);
		m_pMatch = arena_match_create(m_DataDir.c_str(), m_RunDir.c_str(), m_vMapNames[m_Map].c_str(), Players, m_Random(), 1 << 28);
		arena_match_state(m_pMatch, &m_State);

		// At least one player learns in each match.
		float Kind = Uniform();
		int Learner = m_Random() % Players;
		for(int i = 0; i < Players; i++)
		{
			Seat &Seat = m_aSeats[i];
			std::vector<Step> vSteps = std::move(Seat.vSteps); // keeps its memory
			vSteps.clear();
			Seat = {};
			Seat.vSteps = std::move(vSteps);
			if(i == Learner || Kind >= m_Settings.old_share + m_Settings.scripted_share)
				continue;
			if(Kind < m_Settings.scripted_share)
				Seat.control = Uniform() < 0.3f ? 0 : Uniform() < 0.8f ? CONTROL_SCRIPTED : CONTROL_SIMPLE;
			else if(m_Settings.num_old > 0 && Uniform() < 0.6f)
				Seat.control = 1 + m_Random() % m_Settings.num_old;
		}
	}

	void Finish()
	{
		m_aStats[STAT_MATCHES]++;
		// Relative place of the learners: 0 is first and 1 is last.
		int Players = m_State.num_players, Scripted = 0, Old = 0;
		for(int i = 0; i < Players; i++)
		{
			Scripted += m_aSeats[i].control < 0;
			Old += m_aSeats[i].control > 0;
		}
		for(int i = 0; i < Players && (Scripted || Old); i++)
		{
			if(m_aSeats[i].control != 0)
				continue;
			float Better = 0;
			int Others = 0;
			for(int j = 0; j < Players; j++)
				if(m_aSeats[j].control != 0)
				{
					Others++;
					Better += m_State.players[j].score > m_State.players[i].score ? 1 : m_State.players[j].score == m_State.players[i].score ? 0.5f : 0;
				}
			m_aStats[Scripted ? STAT_SCRIPTED_MATCHES : STAT_OLD_MATCHES]++;
			m_aStats[Scripted ? STAT_SCRIPTED_PLACE : STAT_OLD_PLACE] += Better / Others;
		}
		arena_match_destroy(m_pMatch);
		m_pMatch = nullptr;
	}

	// Value of the frozen players that would give points to a player, larger when they are near spikes.
	float Potential(int Player)
	{
		float Sum = 0;
		for(int i = 0; i < m_State.num_players; i++)
		{
			const ArenaPlayer &p = m_State.players[i];
			if(!p.alive || !p.frozen_ticks || p.last_touched_by != Player)
				continue;
			const SpikeInfo &s = CurrentWorld().m_aSpikes[0][CurrentWorld().Index(p.x, p.y)];
			Sum += m_Settings.carry_reward * std::exp(-s.distance * 3);
		}
		return Sum;
	}

	void Tick()
	{
		const World &w = CurrentWorld();
		ArenaInput aInputs[ARENA_MAX_PLAYERS] = {};
		int Players = m_State.num_players;
		for(int i = 0; i < Players; i++)
		{
			Seat &Seat = m_aSeats[i];
			const ArenaPlayer &p = m_State.players[i];
			bool CanAct = p.alive && !p.frozen_ticks;
			if(Seat.control < 0)
				aInputs[i] = Seat.control == CONTROL_SCRIPTED ? m_Scripted[m_Map]->Act(m_State, i) : m_Scripted[m_Map]->ActSimple(m_State, i);
			else if(CanAct)
			{
				bool Decide = m_State.tick % DECISION_TICKS == 0;
				if(Decide)
				{
					Seat.vSteps.emplace_back();
					Step &s = Seat.vSteps.back();
					Observe(w, m_State, i, Seat.memory, s.o);
					float aLogits[LOGITS + MAX_ENEMIES];
					m_aActors[Seat.control].Forward(s.o, aLogits);
					s.log_prob = Sample(s.o, aLogits, Seat.control ? 1.0f : m_Settings.temperature, m_Random, s.a);
					s.reward = 0;
					s.discount = 1;
					Seat.action = s.a;
					Seat.bounce = s.o.bounce;
					if(Seat.control)
						Seat.vSteps.clear();
				}
				aInputs[i] = MakeInput(w, m_State, i, Seat.action, Decide ? &Seat.bounce : nullptr);
				if(Seat.control == 0 && Decide && Seat.action.heads[HEAD_BOUNCE] && Seat.bounce.target >= 0 && aInputs[i].fire)
				{
					m_aStats[STAT_BOUNCES]++;
					Seat.bounce_tick = m_State.tick;
				}
			}
			else
				Seat.action = IDLE;
			Seat.memory.jump = aInputs[i].jump;
			Seat.memory.direction = aInputs[i].direction;
		}

		ArenaState Before = m_State;
		arena_match_step(m_pMatch, aInputs);
		arena_match_state(m_pMatch, &m_State);
		m_aStats[STAT_TICKS]++;

		float Total = 0;
		for(int i = 0; i < Players; i++)
			Total += m_State.players[i].score - Before.players[i].score;
		for(int i = 0; i < Players; i++)
		{
			Seat &Seat = m_aSeats[i];
			const ArenaPlayer &p = m_State.players[i];
			Seat.memory.hook_ticks = p.hook_state == ARENA_HOOK_IDLE ? 0 : Seat.memory.hook_ticks + 1;
			if(Seat.control != 0)
				continue;
			float Gain = p.score - Before.players[i].score;
			m_aStats[STAT_LEARNER_TICKS]++;
			m_aStats[STAT_SCORE] += Gain;
			m_aStats[STAT_KILLS] += p.kills - Before.players[i].kills;
			m_aStats[STAT_DEATHS] += p.deaths - Before.players[i].deaths;
			m_aStats[STAT_FROZEN_TICKS] += p.frozen_ticks > 0;
			int SinceBounce = m_State.tick - Seat.bounce_tick;
			if(SinceBounce >= 7 && SinceBounce <= 10 && Gain >= 1 && p.reload_ticks[ARENA_WEAPON_LASER] < 35)
			{
				m_aStats[STAT_BOUNCE_HITS]++;
				Seat.bounce_tick = -1000;
			}
			float Potential = m_Settings.carry_reward ? this->Potential(i) : 0;
			if(!Seat.vSteps.empty())
			{
				Step &s = Seat.vSteps.back();
				float Reward = Gain - m_Settings.others_weight * (Total - Gain) / (Players - 1);
				s.reward += s.discount * (Reward + m_Settings.gamma * Potential - Seat.potential);
				s.discount *= m_Settings.gamma;
			}
			Seat.potential = Potential;
		}
	}

	// Copies the finished steps of a player, and its last step for the value of the state.
	void Write(Seat &Seat, const Buffers &b, int &Num, int Capacity)
	{
		int Count = Seat.vSteps.size();
		if(Count < 2 || Num + Count > Capacity)
			return;
		for(int n = 0; n < Count; n++, Num++)
		{
			const Step &s = Seat.vSteps[n];
			std::memcpy(b.self + Num * SELF_FEATURES, s.o.self, sizeof(s.o.self));
			std::memcpy(b.enemies + Num * MAX_ENEMIES * ENEMY_FEATURES, s.o.enemies, sizeof(s.o.enemies));
			b.log_prob[Num] = s.log_prob;
			b.reward[Num] = s.reward;
			b.discount[Num] = s.discount;
			b.tile[Num] = s.o.tile;
			b.map[Num] = m_Map;
			b.alive[Num] = s.o.alive;
			b.hookable[Num] = s.o.hookable;
			std::memcpy(b.actions + Num * NUM_HEADS, s.a.heads, NUM_HEADS);
			b.used[Num] = 0;
			for(int h = 0; h < NUM_HEADS; h++)
				b.used[Num] |= UsesHead(s.o, s.a, h) << h;
			b.last[Num] = n == Count - 1;
		}
		std::swap(Seat.vSteps.front(), Seat.vSteps.back());
		Seat.vSteps.resize(1);
	}

	// Stops early when *pStop reaches Round, so that the trainer does not wait for a slow worker.
	int Collect(const Buffers &b, int Capacity, int Wanted, int Round, const volatile int *pStop)
	{
		int Num = 0;
		while(true)
		{
			if(!m_pMatch)
				Start();
			Tick();
			int Waiting = Num;
			for(int i = 0; i < m_State.num_players; i++)
				Waiting += m_aSeats[i].vSteps.size();
			bool Over = m_State.tick >= m_LengthTicks, Enough = Waiting >= Wanted || *pStop >= Round;
			if(!Over && !Enough)
				continue;
			for(int i = 0; i < m_State.num_players; i++)
				Write(m_aSeats[i], b, Num, Capacity);
			if(Over)
				Finish();
			if(Enough)
				return Num;
		}
	}
};

extern "C" {
void rollout_sizes(int *pOut)
{
	int aSizes[] = {SELF_FEATURES, ENEMY_FEATURES, PATCH_SIZE, LOGITS, Actor::NumWeights(), NUM_STATS, NUM_ACTORS};
	std::copy(std::begin(aSizes), std::end(aSizes), pOut);
}

Rollout *rollout_create(const char *data_dir, const char *run_dir, uint64_t seed, int num_maps, const char *const *map_names, const float *map_weights)
{
	auto *p = new Rollout{data_dir, run_dir, std::mt19937_64(seed)};
	p->m_vMapNames.assign(map_names, map_names + num_maps);
	p->m_vMapWeights.assign(map_weights, map_weights + num_maps);
	return p;
}

void rollout_load(Rollout *p, int actor, const float *weights) { p->m_aActors[actor].Load(weights); }

int rollout_collect(Rollout *p, const Settings *settings, const Buffers *buffers, int capacity, int wanted, int round, const int *stop, double *stats)
{
	p->m_Settings = *settings;
	std::fill_n(p->m_aStats, NUM_STATS, 0.0);
	int Num = p->Collect(*buffers, capacity, wanted, round, stop);
	std::copy_n(p->m_aStats, NUM_STATS, stats);
	return Num;
}

// Generalized advantage estimation. Each step has its own discount, because a frozen player skips decisions.
void rollout_advantages(int num, const float *values, const float *reward, const float *discount, const uint8_t *last, float lambda, float *out)
{
	for(int n = num - 1; n >= 0; n--)
	{
		if(last[n])
			out[n] = 0;
		else
			out[n] = reward[n] + discount[n] * values[n + 1] - values[n] + (last[n + 1] ? 0 : discount[n] * lambda * out[n + 1]);
	}
}

// The rest is for the comparison with the NumPy version.
World *world_create(const char *data_dir, const char *name) { return new World(arena_map_load(data_dir, name)); }
void world_patch(World *w, int tile, float *out) { w->Patch(tile, out); }
void world_spikes(World *w, float *out) { std::memcpy(out, w->m_aSpikes[0].data(), w->m_Tiles.size() * 16), std::memcpy(out + w->m_Tiles.size() * 4, w->m_aSpikes[1].data(), w->m_Tiles.size() * 16); }
void world_goals(World *w, int *out) { std::copy(w->m_Goal.begin(), w->m_Goal.end(), out); }

void check_decision(World *w, const ArenaState *s, int player, const int *memory, const float *weights, float *self, float *enemies, int *masks,
	float *logits, ArenaInput *input)
{
	static Actor s_Actor;
	static const float *s_pWeights = nullptr;
	if(s_pWeights != weights || s_Actor.m_pWorld != w)
	{
		s_Actor.Load(weights);
		s_Actor.SetWorld(w);
		s_pWeights = weights;
	}
	static std::mt19937_64 s_Random;
	Observation o;
	Observe(*w, *s, player, {memory[0], memory[1], memory[2]}, o);
	std::memcpy(self, o.self, sizeof(o.self));
	std::memcpy(enemies, o.enemies, sizeof(o.enemies));
	masks[0] = o.alive;
	masks[1] = o.hookable;
	masks[2] = o.bounce.target;
	s_Actor.Forward(o, logits);
	Action a;
	Sample(o, logits, 0, s_Random, a);
	*input = MakeInput(*w, *s, player, a, &o.bounce);
}
}
