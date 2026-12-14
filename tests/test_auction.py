import numpy as np
import pytest

from swarm.auction import runAuction, runMission, weightedTotal
from swarm.baselines import greedyBaseline, solveHungarian
from swarm.comms import Channel
from swarm.models import (
    AuctionResult,
    Capability,
    Message,
    MissionData,
    Payload,
    role,
)
from swarm.scenarios import (
    at,
    complete_graph,
    line_graph,
    make_agent,
    make_target,
    random_instance,
    ring_graph,
    solve,
)

A = Capability.SURVEILLANCE
B = Capability.MAPPING

# ---- helpers ----
# ---- exact cases (unchanged behaviour) ----


def test_no_eligible_agent_leaves_slot_open():
    targets = [
        make_target(0, at(100, 0), 0.5, {role(Capability.STRIKE): {
                                             1: 1.0
                                         }})
    ]
    agents = [make_agent(0, {A}, 0, 0)]
    solve(agents, targets)
    assert agents[0].slot is None
    assert agents[0].winners == {}


def test_closer_agent_wins_the_only_slot():
    targets = [make_target(0, at(100, 0), 0.5, {role(A): {1: 1.0}})]
    agents = [make_agent(0, {A}, 10, 0), make_agent(1, {A}, 400, 0)]
    solve(agents, targets)
    assert agents[0].slot is not None
    assert agents[1].slot is None


def test_identical_agents_both_assigned():
    """Tie-breaking: two identical agents, two identical slots."""
    targets = [make_target(0, at(100, 0), 0.5, {role(A): {2: 1.0}})]
    agents = [make_agent(0, {A}, 0, 0), make_agent(1, {A}, 0, 0)]
    solve(agents, targets)
    assert agents[0].slot is not None
    assert agents[1].slot is not None
    assert agents[0].slot != agents[1].slot


def test_mostlikely_picks_by_probability_not_key_order():
    t = make_target(0, at(0, 0), 0.5, {role(B): {3: 0.1, 1: 0.7, 2: 0.2}})
    assert t.mostLikely() == {role(B): 1}


# ---- new: roles with several capabilities ----


def test_combined_role_needs_one_drone_with_both():
    targets = [make_target(0, at(100, 0), 0.5, {role(A, B): {1: 1.0}})]
    agents = [
        make_agent(0, {A}, 0, 0),
        make_agent(1, {B}, 0, 0),
        make_agent(2, {A, B}, 300, 0),      # farthest, but the only one eligible
    ]
    solve(agents, targets)
    assert agents[2].slot is not None
    assert agents[0].slot is None
    assert agents[1].slot is None


def test_separate_roles_filled_by_separate_drones():
    targets = [
        make_target(0, at(100, 0), 0.5, {
            role(A): {
                1: 1.0
            },
            role(B): {
                1: 1.0
            },
        })
    ]
    agents = [make_agent(0, {A}, 0, 0), make_agent(1, {B}, 0, 0)]
    solve(agents, targets)
    assert agents[0].slot is not None and agents[0].slot.required == role(A)
    assert agents[1].slot is not None and agents[1].slot.required == role(B)


def test_multi_capable_drone_fills_single_role():
    targets = [make_target(0, at(100, 0), 0.5, {role(A): {1: 1.0}})]
    agents = [make_agent(0, {A, B}, 0, 0)]
    solve(agents, targets)
    assert agents[0].slot is not None


# ---- new: distributed-consensus behaviour ----


def test_line_graph_matches_complete_graph_on_simple_case():
    targets = [make_target(0, at(100, 0), 0.5, {role(A): {1: 1.0}})]
    near = [make_agent(i, {A}, x, 0) for i, x in enumerate((10, 200, 400))]
    far = [make_agent(i, {A}, x, 0) for i, x in enumerate((10, 200, 400))]
    solve(near, targets, complete_graph)
    solve(far, targets, line_graph)
    assert [a.slot for a in near] == [a.slot for a in far]


# ---- properties over random instances ----

GRAPHS = [complete_graph, line_graph, ring_graph]
ROLE_SIZES = [1, 2]


@pytest.mark.parametrize("graph", GRAPHS)
@pytest.mark.parametrize("role_size", ROLE_SIZES)
@pytest.mark.parametrize("seed", range(50))
def test_conflict_free(seed, role_size, graph):
    agents, targets = random_instance(seed, max_role_size=role_size)
    solve(agents, targets, graph)
    held = [a.slot for a in agents if a.slot is not None]
    assert len(held) == len(set(held)), f"duplicate slot, seed={seed}"


@pytest.mark.parametrize("graph", GRAPHS)
@pytest.mark.parametrize("role_size", ROLE_SIZES)
@pytest.mark.parametrize("seed", range(50))
def test_assignments_respect_capabilities(seed, role_size, graph):
    agents, targets = random_instance(seed, max_role_size=role_size)
    solve(agents, targets, graph)
    for a in agents:
        if a.slot is not None:
            assert a.slot.required <= a.config.capabilities, f"seed={seed}"


@pytest.mark.parametrize("graph", GRAPHS)
@pytest.mark.parametrize("seed", range(50))
def test_terminates(seed, graph):
    agents, targets = random_instance(seed)
    solution = solve(agents, targets,
                     graph)                 # runAuction raises if it doesn't converge
    assert solution.rounds < 200, f"slow convergence, seed={seed}"


@pytest.mark.parametrize("graph", GRAPHS)
@pytest.mark.parametrize("seed", range(50))
def test_all_tables_agree_after_convergence(seed, graph):
    agents, targets = random_instance(seed)
    solve(agents, targets, graph)
    for a in agents[1:]:
        assert a.winners == agents[0].winners, f"tables disagree, seed={seed}"


@pytest.mark.parametrize("graph", GRAPHS)
@pytest.mark.parametrize("seed", range(50))
def test_held_slots_match_the_shared_table(seed, graph):
    agents, targets = random_instance(seed)
    solve(agents, targets, graph)
    table = agents[0].winners
    for a in agents:
        if a.slot is not None:
            winner_id = table[a.slot].agent_id
            assert winner_id == a.config.agent_id, f"seed={seed}"


@pytest.mark.parametrize("seed", range(20))
def test_deterministic(seed):
    a1, t1 = random_instance(seed)
    a2, t2 = random_instance(seed)
    solve(a1, t1)
    solve(a2, t2)
    assert [a.slot for a in a1] == [a.slot for a in a2], f"seed={seed}"


@pytest.mark.parametrize("graph", GRAPHS)
@pytest.mark.parametrize("seed", range(50))
def test_distributed_to_hungarian(seed, graph):
    agents, targets = random_instance(seed)
    distr_auction_result = solve(agents, targets, graph)
    hung_total, _ = solveHungarian(
        agents,
        targets=targets,
    )
    assert distr_auction_result.total <= hung_total + 1e-6
    assert hung_total / 2 <= distr_auction_result.total


@pytest.mark.parametrize("graph", GRAPHS)
@pytest.mark.parametrize("seed", range(50))
def test_auction_is_equal_to_greedy_with_no_ties(seed, graph):
    a, t = random_instance(seed=seed, multiple_slots_per_target=False)
    auction_results = solve(a, t, graph)
    greedy_results = greedyBaseline(a, t)
    assert auction_results.total == pytest.approx(greedy_results[0])
    assert auction_results.filled == pytest.approx(greedy_results[1])


@pytest.mark.parametrize("graph", GRAPHS)
@pytest.mark.parametrize("seed", range(50))
def test_raw_is_equal_to_weighted_when_k_is_zero(seed, graph):
    a, t = random_instance(seed=seed, multiple_slots_per_target=False)
    auction_results = solve(a, t, graph)
    raw_total, raw_filled = auction_results.total, auction_results.filled
    weighted_total, weighted_filled = weightedTotal(auction_results.winners)
    assert raw_total == pytest.approx(weighted_total)
    assert raw_filled == weighted_filled


@pytest.mark.parametrize("graph", GRAPHS)
@pytest.mark.parametrize("k", [0.1, 1.0])
@pytest.mark.parametrize("seed", range(40))
def test_tables_consistent_with_scarcity(seed, k, graph):
    """Larger instances with scarcity weighting, where drones lose and switch slots."""
    agents, targets = random_instance(seed,
                                      n_agents=12,
                                      n_targets=6,
                                      max_role_size=2,
                                      scarcity_k=k)
    solve(agents, targets, graph)
    table = agents[0].winners
    holders = {a.config.agent_id: a.slot for a in agents}
    for a in agents[1:]:
        assert a.winners == table, "tables disagree"
    for slot, bid in table.items():
        assert holders[
            bid.
            agent_id] == slot, "table names a winner that does not hold the slot"


@pytest.mark.parametrize("graph", GRAPHS)
@pytest.mark.parametrize("seed", range(5))
def test_run_mission(seed, graph):
    agents, targets = random_instance(seed,
                                      n_agents=6,
                                      n_targets=3,
                                      max_role_size=2,
                                      scarcity_k=0.1)
    hung_total, _ = solveHungarian(
        agents,
        targets=targets,
    )
    channel = Channel[Payload](graph([a.config.agent_id for a in agents]))
    mission_data = MissionData.fromTargets(targets)
    auction_result = runMission(agents, channel, mission_data)
    consistent = True
    arrived = True
    for a in agents:
        if a.winners != agents[0].winners:
            consistent = False
        if a.slot is not None:
            slot_position = mission_data.slotPosition(a.slot)
            if a.config.platform.value.can_hover:
                if np.linalg.norm(
                        np.array(a.state.estimate.position) -
                        np.array(slot_position)) > 1:         # within a meter
                    arrived = False
            else:
                if np.linalg.norm(
                        np.array(a.state.estimate.position) -
                        np.array(slot_position)
                ) > 1.2 * a.config.platform.value.loiter_radius:
                    arrived = False

    assert (consistent & arrived
            ) == auction_result.converged             # check that converged actually works
    assert auction_result.converged                   # small instances actually converge before max time
    assert auction_result.total <= hung_total + 1e-9  # still bounded by Hungarian


@pytest.mark.parametrize("graph", GRAPHS)
@pytest.mark.parametrize("seed", range(30))
@pytest.mark.parametrize("k", {0.0, 0.1})
def test_static_auction_w_delay(seed, graph, k):
    agents, targets = random_instance(seed,
                                      n_agents=6,
                                      n_targets=3,
                                      max_role_size=2,
                                      scarcity_k=k)
    channel = Channel[Payload](edge_list=graph(
        [a.config.agent_id for a in agents]),
                               message_delay=3)
    hungarian_result = solveHungarian(agents, targets)
    auction_result = runAuction(agents,
                                channel,
                                mission_data=MissionData.fromTargets(targets))
    assert auction_result.total <= hungarian_result[0] + 1e-6

    winners_tables: list[dict] = [{
        s: b.agent_id
        for s, b in a.winners.items()
    } for a in agents]
    reference = winners_tables[0]
    assert all(winners == reference
               for winners in winners_tables)         # all tables agree

    self_reported_slots = {
        a.config.agent_id: a.slot
        for a in agents if a.slot is not None
    }
    assert all(
        self_reported_slots.get(id) == s for s, id in reference.items()
    )                                                                   # assert all of the agents belief about there slot matches winners
    assert all(reference.get(s) == id for id, s in self_reported_slots.items())

    assert len(set(self_reported_slots.values())) == len(
        self_reported_slots
    )                                                     # assert that no slot is held by two different agents, set collapses duplicates

    assert len(set(reference.values())) == len(reference)


def test_agent_with_higher_mission_time_loses():
    agent_newer = make_agent(0, {A, B}, 0.0, 0.0)
    agent_older = make_agent(1, {A, B}, 0.0, 0.0)
    target = make_target(0, at(100, 100), 0.5, {role(A): {1: 1.0}})

    agent_newer.mission_time = 1.0
    agent_older.mission_time = 5.0

    assert agent_newer.makeScore(target) > agent_older.makeScore(target)


@pytest.mark.parametrize("seed", range(30))
@pytest.mark.parametrize("k", (0.1, 0.25, 0.5))
def test_different_topologies_same_winners_with_nonzero_k(seed, k):
    results = []
    for graph in GRAPHS:
        agents, targets = random_instance(seed,
                                          n_agents=12,
                                          n_targets=6,
                                          max_role_size=2,
                                          scarcity_k=k)
        channel = Channel[Payload](
            edge_list=graph([a.config.agent_id for a in agents]))
        # append results to results
        results.append(
            runAuction(agents=agents,
                       channel=channel,
                       mission_data=MissionData.fromTargets(targets)))

    # Inject census prior to running auction, rerun auction
    agents, targets = random_instance(seed,
                                      n_agents=12,
                                      n_targets=6,
                                      max_role_size=2,
                                      scarcity_k=k)
    full_census = Message(
        send_id=-1,
        receiver_id=-1,
        payload=Payload(winners={},
                        census={a.config.agent_id: a.config
                                for a in agents}),
        send_step=0)
    for a in agents:
        a.updateCensus([full_census])
    channel = Channel[Payload](
        edge_list=line_graph([a.config.agent_id for a in agents]))
    results.append(
        runAuction(agents=agents,
                   channel=channel,
                   mission_data=MissionData.fromTargets(targets)))

    # put all of the results per topology and for both learned and frozen into one set
    comparison_set = set()
    for result in results:
        comparison_set.add(
            frozenset(
                (slot, bid.agent_id) for slot, bid in result.winners.items()))
    # assert every element is the same (all auctions converged to the same winners table)
    assert len(comparison_set) == 1, f"seed={seed}, k={k}"
