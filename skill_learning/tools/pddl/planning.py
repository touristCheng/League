"""Base class for an tools.
"""

import time
import heapq as hq
import numpy as np
from pddlgym.utils import get_object_combinations
from .utils import compute_static_preds, compute_dr_reachable_lits, ground_literal
from .data_structures import *
from .structs import LiteralConjunction, Operator, robot, extend_mapping
from copy import deepcopy
from functools import partial

class Planner:
    """BaseApproach definition.
    """
    def __init__(self, oprators, state_preds, args, seed=0):
        """All approaches are initialized with a simulator and the predicates.
        The samplers are bundled within the action_preds.
        """
        self._args = args
        self._state_preds = state_preds
        self._seed = seed
        self._num_calls = 0

        self._operators = oprators
        self._ground_operators = None

    def verify_lits(self, state, expected_lits):
        for lit in expected_lits:
            # Found a mismatch between expected sequence
            # and actual trajectory
            if not lit.holds(state):
                print(lit, "not holds!")
                return False
        return True

    def plan_with_simulator(self, simulator, init_state, goal_spec, max_steps_per_skill, max_num_tries, timeout=5):
        skeleton_gen = self._skeleton_generator(init_state, goal_spec, timeout)
        sampler_rng = np.random.RandomState(self._seed+self._num_calls)
        self._num_calls += 1
        while True:
            try:
                skeleton, expected_lits_sequence = next(skeleton_gen)
            except StopIteration:
                break
            plan_res = self._sample_continuous_values_with_simulator(
                simulator=simulator, skeleton=skeleton, expected_lits_sequence=expected_lits_sequence,
                rng=sampler_rng, max_num_tries=max_num_tries, max_steps_per_skill=max_steps_per_skill)
            # currently only consider the first generated skeleton
            return plan_res

    def _sample_continuous_values_with_simulator(self, simulator, skeleton,
                                                 expected_lits_sequence, rng,
                                                 max_num_tries, max_steps_per_skill):
        """Backtracking search over continuous values.
        """
        assert len(skeleton) > 0
        assert len(skeleton) == len(expected_lits_sequence)-1

        # print("plans: ")
        # [print(op.action) for op in skeleton]

        cur_idx = 0
        num_tries = [0 for _ in skeleton]
        idx_to_max_num_tries = [max_num_tries if any(v.is_continuous for v in op.action.variables)
                                else 1 for op in skeleton]
        traj = [None for _ in skeleton]
        training_data = []

        progress = 0

        while cur_idx < len(skeleton):
            assert num_tries[cur_idx] < idx_to_max_num_tries[cur_idx]
            num_tries[cur_idx] += 1
            op = skeleton[cur_idx]

            cur_state = simulator.get_full_state()

            sample: SampElem = self._sample_act_args(cur_state, op.action, rng)
            sim_state = simulator.get_sim_state()
            traj[cur_idx] = sim_state

            # print("sample: ", op.action, sample)

            exe_res: ExeRes = op.execute(env=simulator, goal_sample=sample,
                                         params=op.action.variables,
                                         max_steps=max_steps_per_skill,
                                         render=self._args.render)

            # print("exe: ", op.action, exe_res.success)

            progress += (max(exe_res.rewards) * 1./ len(skeleton))

            # progress[cur_idx] = max(progress[cur_idx], np.max(exe_res.progress))
            if exe_res.success:
                predicate_satisfied = self.verify_lits(exe_res.ending_state,
                                                       expected_lits_sequence[cur_idx+1])
                if predicate_satisfied:
                    cur_idx += 1
                    continue
                else:
                    training_data.append(DataElem(op_name=op.name, skill_name=str(op.action), sim_state=sim_state,
                                                  goal_sample=sample, params=op.action.variables))
                    # also need to improve the policy as effects do not hold
            else:
                training_data.append(DataElem(op_name=op.name, skill_name=str(op.action), sim_state=sim_state,
                                              goal_sample=sample, params=op.action.variables))

            while num_tries[cur_idx] == idx_to_max_num_tries[cur_idx]:
                num_tries[cur_idx] = 0
                cur_idx -= 1
                if cur_idx < 0:
                    return TrainPlanRes(success=False, data=training_data,
                                        skeleton=skeleton, info=progress)
                    # backtracking exhausted
            simulator.set_sim_state(traj[cur_idx])

        return TrainPlanRes(success=True, data=training_data,
                            skeleton=skeleton, info=progress)


    def _parser(self, state, ):
        assert isinstance(state, dict)
        lits = set()
        for pred in self._state_preds:
            lits |= pred.get_ground_literals(state)
        return lits

    def _skeleton_generator(self, init_state, goal_spec, timeout):
        start_time = time.time()
        prio_rng = np.random.RandomState(self._seed+self._num_calls)
        self._num_calls += 1
        discrete_objs = sorted({o for o in init_state if \
                                (not o.is_continuous and o != robot)})
        lits = self._parser(init_state)

        self._prepare_data_structures(lits, discrete_objs)

        if not self._is_reachable(lits, goal_spec):
            print(f"Goal {goal_spec} not reachable")
            raise ValueError

        queue = []
        root_node = Node(lits=lits, skeleton=[], lits_sequence=[lits])
        hq.heappush(queue, (0, prio_rng.uniform(), root_node))
        goal_lits = set(goal_spec.literals)

        check_lits = set()
        check_lits.add(tuple(sorted(list(root_node.lits))))

        while queue and (time.time()-start_time < timeout):
            _, _, node = hq.heappop(queue)
            if node.lits is None or goal_lits.issubset(node.lits):
                # If this skeleton satisfies the high-level goal, yield it.
                yield node.skeleton, node.lits_sequence
            if node.lits is None or not goal_lits.issubset(node.lits):
                # Otherwise, generate successors.
                for child_node in self._get_successors(node):
                    priority = len(child_node.skeleton)
                    lits = tuple(sorted(list(child_node.lits)))
                    if lits not in check_lits:
                        check_lits.add(lits)
                        hq.heappush(queue, (priority, prio_rng.uniform(), child_node))

    def _prepare_data_structures(self, lits, discrete_objs):
        assert self._operators is not None
        # Cache the operators ground with the discrete objects.
        # These will have placeholders for continuous objects that will be
        # filled dynamically during search (to add a timestep index).
        ground_operators = self._ground_ops(self._operators, discrete_objs)
        # Filter out ground operators that don't satisfy static facts.

        static_preds = compute_static_preds(
            ground_operators, {lit.predicate for lit in lits})
        static_facts = {lit for lit in lits
                        if lit.predicate in static_preds}
        # only keeps predicates that in operators' effects

        ground_operators = [op for op in ground_operators
                            if self._static_facts_satisfied(
                                op, static_preds, static_facts)]

        self._ground_operators = ground_operators

    def _get_successors(self, node):
        # Check whether each ground operator has satisfied the
        # DISCRETE preconditions.
        for operator in self._get_applicable_operators(
                self._ground_operators, node.lits):
            child_lits = self._apply_operator(operator, node.lits)
            child_skeleton = node.skeleton+[operator]
            # Add the CONTINUOUS preconditions as constraints, to be
            # dealt with by the optimizer.
            child_constraints = set()
            for lit in operator.preconds.literals:
                if lit == operator.action:
                    continue
                if any(o.is_continuous for o in lit.variables):
                    child_constraints.add(lit)
            yield Node(lits=child_lits, skeleton=child_skeleton,
                       lits_sequence=node.lits_sequence+[child_lits],
                       parent=node)

    def _is_reachable(self, lits, goal_spec):
        dr_reachables = compute_dr_reachable_lits(lits, self._ground_operators)
        return set(goal_spec.literals).issubset(dr_reachables)

    def _ground_ops(self, operators, discrete_objs):
        """Return a grounded version of the given lifted operators,
        using the given set of objects.
        """
        ground_operators = []
        for operator in operators:
            if len(operator.preconds.literals) <= 1:
                continue
            params = operator.params
            objects = discrete_objs+[p for p in params if p.is_continuous]
            type_to_parent_types = {obj.var_type: obj.var_type.parent_types | {obj.var_type} for obj in objects}
            choices = list(get_object_combinations(
                objects, len(params), var_types=[p.var_type for p in params],
                type_to_parent_types=type_to_parent_types,
                allow_duplicates=False))

            for ground_params in choices:
                sigma = dict(zip(params, ground_params))
                # create mapping for substitution

                ground_operator = self._create_ground_operator(operator, sigma)
                # If the ground operator has non-unique action arguments, do not
                # consider (this is explicitly disallowed)

                action_args = ground_operator.action.variables
                if len(action_args) != len(set(action_args)):
                    continue
                ground_operators.append(ground_operator)

        return ground_operators

    @staticmethod
    def _create_ground_operator(operator, sigma):
        """Substitute the params of the operator.
        """
        assert set(operator.params) == set(sigma)

        sigma = extend_mapping(sigma)

        ground_params = [sigma[p] for p in operator.params]
        ground_action = ground_literal(operator.action, sigma)
        ground_preconds = LiteralConjunction([ground_literal(lit, sigma) \
            for lit in operator.preconds.literals])
        ground_effects = LiteralConjunction([ground_literal(lit, sigma) \
            for lit in operator.effects.literals])
        models = deepcopy(operator._skill_model)
        ground_operator = Operator(action=ground_action, name=operator.name, trainable=operator.trainable,
                                   params=ground_params, preconds=ground_preconds, effects=ground_effects,
                                   skill_model=models, skill_info=operator._skill_info,)
        return ground_operator

    @staticmethod
    def _static_facts_satisfied(op, static_preds, static_facts):
        """Return whether the given GROUND operator could possibly satisfy
        the given static facts.
        """
        for pre in op.preconds.literals:
            assert not pre.is_negative
            if pre.predicate in static_preds and pre not in static_facts:
                return False
        return True

    @staticmethod
    def _get_applicable_operators(ground_operators, lits):
        for operator in ground_operators:
            applicable = operator.discrete_preconds.issubset(lits)
            if applicable:
                yield operator

    @staticmethod
    def _apply_operator(operator, lits):
        add_effects, delete_effects = set(), set()
        for effect in operator.effects.literals:
            assert not any(o.is_continuous for o in effect.variables)
            if effect.is_anti:
                delete_effects.add(effect.inverted_anti)
            else:
                add_effects.add(effect)
        new_lits = lits.copy()
        new_lits -= delete_effects
        new_lits |= add_effects
        return new_lits

    @staticmethod
    def _sample_act_args(state, skel_act, rng):
        sampler = skel_act.predicate.sample
        sample = sampler(rng, state, *skel_act.variables)
        return sample

class Node:
    """A node for the search over skeletons.
    """
    def __init__(self, lits, skeleton, lits_sequence, parent=None):
        self.lits = lits
        self.skeleton = skeleton
        self.lits_sequence = lits_sequence  # expected sequence of literals
        self.parent = parent

    def __eq__(self, other):
        return len(self.skeleton) == len(other.skeleton)

    def __le__(self, other):
        return len(self.skeleton) <= len(other.skeleton)

    def __lt__(self, other):
        return len(self.skeleton) < len(other.skeleton)