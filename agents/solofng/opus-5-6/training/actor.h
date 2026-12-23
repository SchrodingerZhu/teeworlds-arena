// The policy network. train.py has the same network for PyTorch, and policy.py for NumPy.
#pragma once
#include "observe.h"

#include <random>

constexpr int PATCH_UNITS = 128, SELF_UNITS = 192, ENEMY_UNITS = 64, TRUNK_UNITS = 256;
constexpr int LOGITS = 3 + 2 + 2 + 2 + 2 + NUM_RAYS;

// output = weights * input + bias, with the weights stored for each input.
struct Linear
{
	int m_In, m_Out;
	const float *m_pWeights, *m_pBias;

	const float *Load(const float *p, int In, int Out)
	{
		m_In = In;
		m_Out = Out;
		m_pWeights = p;
		m_pBias = p + In * Out;
		return m_pBias + Out;
	}
	void Add(const float *__restrict pIn, float *__restrict pOut) const
	{
		for(int i = 0; i < m_In; i++)
		{
			float v = pIn[i];
			if(v == 0)
				continue;
			const float *__restrict pRow = m_pWeights + i * m_Out;
			for(int j = 0; j < m_Out; j++)
				pOut[j] += v * pRow[j];
		}
	}
	void Apply(const float *pIn, float *pOut, bool Relu) const
	{
		std::copy_n(m_pBias, m_Out, pOut);
		Add(pIn, pOut);
		for(int j = 0; Relu && j < m_Out; j++)
			pOut[j] = std::max(pOut[j], 0.0f);
	}
};

struct Actor
{
	std::vector<float> m_vWeights;
	Linear m_Patch, m_Self, m_Enemy1, m_Enemy2, m_Query, m_Key, m_Trunk1, m_Trunk2, m_Logits, m_Pointer;
	// The result for each tile of the map, computed on first use.
	const World *m_pWorld = nullptr;
	std::vector<float> m_vPatches;
	std::vector<uint8_t> m_vKnown;

	static constexpr int SHAPES[10][2] = {
		{PATCH_SIZE, PATCH_UNITS}, {SELF_FEATURES + PATCH_UNITS, SELF_UNITS}, {ENEMY_FEATURES, ENEMY_UNITS},
		{ENEMY_UNITS, ENEMY_UNITS}, {SELF_UNITS, ENEMY_UNITS}, {ENEMY_UNITS, ENEMY_UNITS},
		{SELF_UNITS + 2 * ENEMY_UNITS, TRUNK_UNITS}, {TRUNK_UNITS, TRUNK_UNITS}, {TRUNK_UNITS, LOGITS}, {TRUNK_UNITS, ENEMY_UNITS}};

	static int NumWeights()
	{
		int Sum = 0;
		for(auto &s : SHAPES)
			Sum += (s[0] + 1) * s[1];
		return Sum;
	}

	void Load(const float *pWeights)
	{
		m_vWeights.assign(pWeights, pWeights + NumWeights());
		const float *p = m_vWeights.data();
		Linear *apLayers[] = {&m_Patch, &m_Self, &m_Enemy1, &m_Enemy2, &m_Query, &m_Key, &m_Trunk1, &m_Trunk2, &m_Logits, &m_Pointer};
		for(int i = 0; i < 10; i++)
			p = apLayers[i]->Load(p, SHAPES[i][0], SHAPES[i][1]);
		SetWorld(m_pWorld);
	}

	void SetWorld(const World *pWorld)
	{
		m_pWorld = pWorld;
		if(!pWorld)
			return;
		m_vPatches.resize(pWorld->m_Tiles.size() * PATCH_UNITS);
		m_vKnown.assign(pWorld->m_Tiles.size(), 0);
	}

	void Forward(const Observation &o, float *pLogits)
	{
		float *pPatch = &m_vPatches[o.tile * PATCH_UNITS];
		if(!m_vKnown[o.tile])
		{
			m_vKnown[o.tile] = 1;
			float aPatch[PATCH_SIZE];
			m_pWorld->Patch(o.tile, aPatch);
			m_Patch.Apply(aPatch, pPatch, true);
		}
		float aIn[SELF_FEATURES + PATCH_UNITS], aTrunk[SELF_UNITS + 2 * ENEMY_UNITS] = {0};
		std::copy_n(o.self, SELF_FEATURES, aIn);
		std::copy_n(pPatch, PATCH_UNITS, aIn + SELF_FEATURES);
		m_Self.Apply(aIn, aTrunk, true);

		float aQuery[ENEMY_UNITS], aaEnemies[MAX_ENEMIES][ENEMY_UNITS], aScores[MAX_ENEMIES];
		float *pMean = aTrunk + SELF_UNITS, *pMax = pMean + ENEMY_UNITS;
		m_Query.Apply(aTrunk, aQuery, false);
		float Largest = -1e9f, Sum = 0;
		for(int e = 0; e < MAX_ENEMIES; e++)
		{
			if(!(o.alive >> e & 1))
				continue;
			float aHidden[ENEMY_UNITS], aKey[ENEMY_UNITS];
			m_Enemy1.Apply(o.enemies[e], aHidden, true);
			m_Enemy2.Apply(aHidden, aaEnemies[e], true);
			m_Key.Apply(aaEnemies[e], aKey, false);
			aScores[e] = 0;
			for(int j = 0; j < ENEMY_UNITS; j++)
			{
				aScores[e] += aQuery[j] * aKey[j] / 8;
				pMax[j] = std::max(pMax[j], aaEnemies[e][j]);
			}
			Largest = std::max(Largest, aScores[e]);
		}
		for(int e = 0; e < MAX_ENEMIES; e++)
			if(o.alive >> e & 1)
				Sum += aScores[e] = std::exp(aScores[e] - Largest);
		for(int e = 0; e < MAX_ENEMIES; e++)
			if(o.alive >> e & 1)
				for(int j = 0; j < ENEMY_UNITS; j++)
					pMean[j] += aScores[e] / Sum * aaEnemies[e][j];

		float aHidden1[TRUNK_UNITS], aHidden2[TRUNK_UNITS], aPointer[ENEMY_UNITS];
		m_Trunk1.Apply(aTrunk, aHidden1, true);
		m_Trunk2.Apply(aHidden1, aHidden2, true);
		m_Logits.Apply(aHidden2, pLogits, false);
		m_Pointer.Apply(aHidden2, aPointer, false);
		for(int e = 0; e < MAX_ENEMIES; e++)
		{
			float &Logit = pLogits[LOGITS + e];
			Logit = -1e9f;
			if(!(o.hookable >> e & 1))
				continue;
			Logit = 0;
			for(int j = 0; j < ENEMY_UNITS; j++)
				Logit += aPointer[j] * aaEnemies[e][j] / 8;
		}
	}
};

// The aim matters only when the hook starts, and a masked head has only one choice.
inline bool UsesHead(const Observation &o, const Action &a, int Head)
{
	if(Head == HEAD_HAMMER)
		return o.can_hammer;
	if(Head == HEAD_BOUNCE)
		return o.can_bounce;
	if(Head == HEAD_AIM)
		return a.heads[HEAD_HOOK] && o.self[6] == 1; // the hook is idle
	return true;
}

// Samples an action and returns its log probability. A temperature of 0 takes the most probable choices.
template<class Random>
float Sample(const Observation &o, const float *pLogits, float Temperature, Random &Rng, Action &a)
{
	float Total = 0;
	for(int h = 0; h < NUM_HEADS; pLogits += HEAD_SIZE[h++])
	{
		a.heads[h] = 0;
		if(!UsesHead(o, a, h))
			continue;
		int Size = HEAD_SIZE[h], Best = std::max_element(pLogits, pLogits + Size) - pLogits;
		float Sum = 0, aP[NUM_RAYS + MAX_ENEMIES];
		for(int i = 0; i < Size; i++)
			Sum += aP[i] = std::exp((pLogits[i] - pLogits[Best]) / std::max(Temperature, 0.01f));
		float u = std::uniform_real_distribution<float>(0, Sum)(Rng);
		int Choice = 0;
		while(Choice < Size - 1 && (u -= aP[Choice]) >= 0)
			Choice++;
		if(aP[Choice] <= 0 || Temperature == 0)
			Choice = Best;
		a.heads[h] = Choice;
		Total += std::log(aP[Choice] / Sum);
	}
	return Total;
}
