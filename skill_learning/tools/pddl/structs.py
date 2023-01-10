"""Define structs that are useful throughout the code.
"""

import itertools
import numpy as np
from pddlgym import structs as pddlgym_structs
from pddlgym.parser import Operator as PDDLGymOperator
from collections import defaultdict
from functools import partial
from .data_structures import ExeRes


class Type(pddlgym_structs.Type):
    """Like a PDDLGym type, but entities contain a value in addition to a name.
    """
    is_continuous = False
    parent_types = set()

    def set_parent_types(self, parent_types):
        self.parent_types = set(parent_types)

    def __call__(self, entity_name, entity_value=None):
        assert entity_value is None, "Discrete entities can't have a value"
        return TypedEntity.__new__(TypedEntity, entity_name, self, entity_value)  # pylint:disable=too-many-function-args

    def __hash__(self):
        return hash(str(self))


class ContinuousType(Type):
    """A continuous type
    """
    is_continuous = True
    _anonymous_count = itertools.count()

    def set_sampler(self, sampler):
        """Sets sampler function. Sampler takes in a rng and returns a value
        in the domain of this type. For example, if this type takes values
        between 0 and 1, then a sampler is `lambda rng : rng.uniform(0, 1)`.
        """
        self._sampler = sampler  # pylint:disable=attribute-defined-outside-init

    def sample(self, rng, entity_name=None):
        """Draw a sample from the sampler
        """
        assert hasattr(self, "_sampler"), "Must set sampler before sampling"
        if not entity_name:
            entity_name = f"{str(self)}{next(self._anonymous_count)}"
        return self(entity_name, self._sampler(rng))

    @property
    def dim(self):
        """Return the dimensionality of this type.
        """
        val = self.sample(np.random).value
        if isinstance(val, (list, np.ndarray)):
            return len(val)
        return 1

    def __call__(self, entity_name, entity_value=None):
        if not entity_name.startswith("?") and entity_value is None:
            raise Exception("Continuous entities must have a value, unless "
                            "they're lifted expressions (name starts with a ?)")
        return TypedEntity.__new__(TypedEntity, entity_name, self, entity_value,  # pylint:disable=too-many-function-args
                                   True)

    def __getstate__(self):
        """For pickling"""
        state = self.__dict__.copy()
        # Don't pickle sampler
        if hasattr(self, "_sampler"):
            del state["_sampler"]
        return state

    def __setstate__(self, state):
        """For pickling"""
        self.__dict__.update(state)
        # Sampler must be reset by calling set_sampler


class TypedEntity(pddlgym_structs.TypedEntity):
    """Like a PDDLGym entity, but contains a value in addition to a name.
    """
    def __new__(cls, name, var_type, value=None, is_continuous=False):
        obj = pddlgym_structs.TypedEntity.__new__(cls, name, var_type)  # pylint:disable=too-many-function-args
        if value is None:  # use name as value
            obj.value = obj.name
        else:
            obj.value = value
        obj.is_continuous = is_continuous
        return obj


class Predicate(pddlgym_structs.Predicate):
    """PDDLGym predicates but with some methods to support classification.
    """
    def __init__(self, name, arity, var_types=None, is_anti=False,
                 is_action_pred=False, sampler=None,
                 get_satisfying_args=None, holds=None):
        """The arguments that are different from pddlgym's Predicate class are:
        is_action_pred, sampler, get_satisfying_args, holds.
        - if is_action_pred=True, then don't provide get_satisfying_args / holds
        - else, get_satisfying_args is a function from state to a set of tuples
          of all arguments of this predicate that hold in that state; holds is a
          function from state and arguments to whether this predicate holds
          with those arguments in that state
          -- if get_satisfying_args is not provided, default implementation used
        - if is_action_pred=True, must provide a sampler function. A sampler is
        a function from (rng, state, *args) to a tuple of continuous argument
        values, where *args are the discrete argument values.
        """
        super().__init__(name, arity, var_types=var_types, is_anti=is_anti)
        assert is_action_pred in (True, False)
        self._is_action_pred = is_action_pred
        self._sampler = sampler
        if is_action_pred:
            assert get_satisfying_args is None and holds is None
            assert sampler is not None
            self._holds = None
            self._get_satisfying_args = None
        else:
            assert holds is not None
            assert sampler is None
            self._holds = holds
            if get_satisfying_args is not None:
                self._get_satisfying_args = get_satisfying_args
            else:
                self._get_satisfying_args = self._default_get_satisfying_args

    def __call__(self, *variables):
        var_list = list(variables)
        assert len(var_list) == self.arity
        return Literal(self, var_list)

    def get_ground_literals(self, state):
        """Get all ground literals for this predicate that hold in the
        given low-level state.
        """
        lits = set()

        for args in self._get_satisfying_args(state):
            assert self.holds(state, *args)
            lits.add(self(*args))

        return lits

    def holds(self, state, *args):
        """Return whether the ground literal self(*args) holds in the
        given low-level state.
        """
        return self._holds(state, *args)

    def _default_get_satisfying_args(self, state):
        if any(var_type.is_continuous for var_type in self.var_types):
            raise Exception("Can't use default get_satisfying_args for "
                            "predicates with continuous arguments!")
        domains = []
        for var_type in self.var_types:
            domains.append([obj for obj in state
                            if obj != robot and (var_type == obj.var_type or
                                                 var_type in obj.var_type.parent_types)])
        satisfying_args = set()

        for choice in itertools.product(*domains):
            if len(choice) != len(set(choice)):
                continue  # ignore duplicate arguments
            if self.holds(state, *choice):
                satisfying_args.add(choice)
        return satisfying_args

    @property
    def positive(self):
        return self.__class__(self.name, self.arity, self.var_types,
                              is_anti=self.is_anti,
                              is_action_pred=self._is_action_pred,
                              sampler=self._sampler,
                              get_satisfying_args=self._get_satisfying_args,
                              holds=self._holds)

    @property
    def negative(self):
        raise Exception("Should never get here")

    @property
    def inverted_anti(self):
        return self.__class__(self.name, self.arity, self.var_types,
                              is_anti=(not self.is_anti),
                              is_action_pred=self._is_action_pred,
                              sampler=self._sampler,
                              get_satisfying_args=self._get_satisfying_args,
                              holds=self._holds)

    def sample(self, rng, state, *args):
        """Run the sampler. Only usable on action predicates.
        """
        assert self._is_action_pred
        return self._sampler(*args, state=state, rng=rng)


class Literal(pddlgym_structs.Literal):
    """Just add a small convenience method for checking holds().
    """
    def holds(self, state):  # pylint:disable=arguments-differ
        """Return whether this ground literal holds in the given
        low-level state.
        """
        return self.predicate.holds(state, *self.variables)


class LiteralConjunction(pddlgym_structs.LiteralConjunction):
    """Just add a small convenience method for checking holds().
    """
    def holds(self, state):  # pylint:disable=arguments-differ
        """Return whether this ground literal holds in the given
        low-level state.
        """
        return all(lit.holds(state) for lit in self.literals)


class LiteralDisjunction(pddlgym_structs.LiteralDisjunction):
    """Just add a small convenience method for checking holds().
    """
    def holds(self, state):  # pylint:disable=arguments-differ
        """Return whether this ground literal holds in the given
        low-level state.
        """
        return any(lit.holds(state) for lit in self.literals)


def parse_structured_state(structured_state, state_preds):
    # move this to py
    assert isinstance(structured_state, dict)
    lits = set()
    for pred in state_preds:
        lits |= pred.get_ground_literals(structured_state)
    return lits

def extract_params(literals: list,):
    def get_finest_type(types):
        assert types
        if len(types) == 1:
            return types[0]
        pointer = 0
        for i in range(1, len(types)):
            if types[i] in types[pointer].parent_types:
                pass
            elif types[pointer] in types[i].parent_types:
                pointer = i
            else:
                raise ValueError("An entity must belong to a single type hierarchy.")
        return types[pointer]

    params = sorted({v for lit in literals
                     for v in lit.variables})
    name_to_type = defaultdict(list)
    for p in params:
        name_to_type[p.name].append(p.var_type)

    merged_params = set()
    for name, types in name_to_type.items():
        this_type = get_finest_type(types)
        merged_params.add(this_type(name))
    return sorted(merged_params)

def extend_mapping(sigma: dict):
    ext_sigma = sigma.copy()
    for k, v in sigma.items():
        for p_type in k.var_type.parent_types:
            ext_sigma[p_type(k.name)] = v
    return ext_sigma

def make_operator(action: Literal, preconds, effects,
                  trainable, skill_info, model=None):

    assert "force_grip_cmd" in skill_info
    assert "reward_fn" in skill_info
    assert "check_success" in skill_info
    assert "get_state" in skill_info
    force_grip_cmd = skill_info["force_grip_cmd"]
    assert force_grip_cmd in ["Close", "Open", "NA", None]

    params = extract_params(preconds + [action])
    preconds = LiteralConjunction(sorted(preconds) + [action])
    effects = LiteralConjunction(sorted(effects))
    lifted_operator = Operator(name=action.predicate.name,
                               trainable=trainable,
                               preconds=preconds,
                               action=action,
                               params=params,
                               effects=effects,
                               skill_model=model,
                               skill_info=skill_info)
    return lifted_operator

class Operator(PDDLGymOperator):
    """Include in the operator a reference to the associated action.
    """
    def __init__(self, action: Literal, trainable, name: str, params: list, preconds, effects,
                 skill_model=None, skill_info={}):
        self.action = action
        self.trainable = trainable
        self._skill_model = skill_model
        self._skill_info = skill_info

        super().__init__(name, params, preconds, effects)
        # Cache discrete preconditions
        self.discrete_preconds = set()
        for lit in self.preconds.literals:
            # Ignore all preconditions involving continuous arguments
            if any(o.is_continuous for o in lit.variables):
                continue
            # Ignore action precondition
            if lit == self.action:
                continue
            self.discrete_preconds.add(lit)

    def update_models(self, skill_model):
        self._skill_model = skill_model

    def get_confidence(self, state, goal_sample):
        assert self._skill_model
        return self._skill_model.get_confidence(state=state, goal_sample=goal_sample)

    def execute(self, env, goal_sample, params, max_steps, render=False):
        reward_fn = partial(self._skill_info.get("reward_fn"), *params)
        check_success = partial(self._skill_info.get("check_success"), *params)
        get_state = partial(self._skill_info.get("get_state"), *params)
        force_grip_cmd = self._skill_info.get("force_grip_cmd")

        exe_res: ExeRes = self._skill_model.execute(env=env,
                                                    goal_sample=goal_sample,
                                                    max_steps=max_steps,
                                                    reward_fn=reward_fn,
                                                    check_success=check_success,
                                                    get_state=get_state,
                                                    force_grip_cmd=force_grip_cmd,
                                                    render=render)
        return exe_res


robot = Type("robot")("robot")
