import numpy as np

from maze_poc.agent.agent_maze import run_agent, update_matrix_agent
from maze_poc.core.core_algorithms import get_ates_point, ates_update_matrix_positive, extend_action_space, \
    get_list_positive_and_negative
from maze_poc.env.element_maze import base_actions, position_states, init_element, position_observes
import jax

from maze_poc.env.environtment_maze import build_matrix_c
from utils.util import get_max_index

# =========================================================
# Initialize agent model
# =========================================================

init_element(6)

# agent_model_init = extend_action_space("JUMP_UP")
agent_model_init = update_matrix_agent()

# =========================================================
# Initial observation
# =========================================================

np.set_printoptions(threshold=np.inf, linewidth=300)
print(agent_model_init.B)

# S00 S01 S02 S03 S04 S05
# S10 S11 S12 S13 S14 S15
# S20 S21 S22 S23 S24 S25
# S30 S31 S32 S33 S34 S35
# S40 S41 S42 S43 S44 S45
# S50 S51 S52 S53 S54 S55

# =========================================================
# Initial recurrent variables
# =========================================================

qs_prior = None
RANDOM_SEED = 250
rng_key = jax.random.PRNGKey(RANDOM_SEED)

history = []

previous_action = ""
belief_prob = 0.5

summary_learning_log = []
summary_step_log = []
history_log = []

agent_model = agent_model_init

previous_step = {}
interaction_count = 0
list_obstacle = []

for episode in range(5):
    history_log = []
    print(f"\n================ Episode {episode + 1} ================")

    """
    # S00 S01 S02 S03 S04 S05
    # S10 S11 S12 S13 S14 S15
    # S20 S21 S22 S23 S24 S25
    # S30 S31 S32 S33 S34 S35
    # S40 S41 S42 S43 S44 S45
    # S50 S51 S52 S53 S54 S55
    """

    position_observed = "P55"
    target_goal = ""
    if episode == 0:
        target_goal = "P00"
        list_obstacle = ["P01", "P11", "P30", "P31"]
    if episode == 1:
        target_goal = "P05"
        list_obstacle = ["P14", "P15", "P12", "P02"]
    if episode == 2:
        target_goal = "P30"
        list_obstacle = ["P20", "P21", "P31", "P41"]
    if episode == 3:
        target_goal = "P12"
        list_obstacle = ["P13", "P22", "P23", "P21", "P11", "P03"]
    if episode == 4:
        target_goal = "P23"
        list_obstacle = ["P14", "P24", "P34", "P33", "P32", "P22"]

    build_matrix_c(agent_model, position_observes, target_goal)
    for t in range(700):
        # if interaction_count == 123:
        #     agent_model_exp = extend_action_space("JUMP_UP")
        #     agent_model = agent_model_exp
        #     print("XXX_Expanded Action")
        interaction_count = interaction_count + 1
        print(
            f"\n================ AGENT LOOP STEP {t + 1} ================"
        )

        # =========================================================
        # Run one Active Inference interaction step
        # =========================================================
        result = run_agent(
            model_agent=agent_model,
            position_observed=position_observed,
            lst_obstacle=list_obstacle,
            qs_prior_input=qs_prior,
            rng_key=rng_key,
        )

        history.append(result)

        # =========================================================
        # Step summary
        # =========================================================
        print("\n===== STEP SUMMARY =====")

        print(
            "Current observation:",
            result["current_position"],
        )

        if result["current_position"] == target_goal:
            print(f"\n===GOAL AT {episode + 1} === BY {t + 1}")
            break

        # =========================================================

        lst_current_distribution = result["current_belief"].tolist()
        lst_predicted_distribution = result["predicted_prior_next"].tolist()

        current_belief = position_states[get_max_index(lst_current_distribution)]

        step_log = {
            "step_index": t,
            "from_observation": result["current_position"],
            "current_belief_lst": result["lst_obj_belief"],
            "from_state_belief": result["current_position_map"],
            "from_state_belief_distribution": max(lst_current_distribution),
            "chosen_action": result["chosen_action"],
            "to_observation": result["next_position"],
            "to_state_belief": current_belief,
            "to_state_belief_distribution": max(lst_predicted_distribution),
        }

        history_log.append(step_log)

        if t > 0 and previous_action:
            lst_previous = previous_step["current_belief_lst"]
            lst_current = step_log["current_belief_lst"]
            for previous in lst_previous:
                previous_name = previous.split(": ")[0]
                previous_distribute = float(previous.split(": ")[1])
                if previous_distribute > 0.0:
                    print("___ZZZ: " + previous_name)
                    for current in lst_current:
                        current_name = current.split(": ")[0]
                        current_distribute = float(current.split(": ")[1])
                        if current_distribute > 0.0:
                            current_belief_distribution = previous_distribute * current_distribute

                            point = get_ates_point(previous_action, previous_name, current_name, agent_model,
                                                   current_belief_distribution, 30)
                            EPS = 1e-10
                            if point <= EPS:
                                break
                            agent_model = ates_update_matrix_positive(previous_action, previous_name, current_name,
                                                                      agent_model,
                                                                      point)

                            # todo linhth

        previous_step = step_log

        previous_action = result["chosen_action"]

        previous_belief_lst = lst_current_distribution

        # Optional diagnostic only:
        current_comfort_map = result["current_position_map"]

        qs_prior = result["predicted_prior_next"]

        position_observed = result["next_position"]

        rng_key = result["rng_key"]


agent_model = get_list_positive_and_negative(history_log, "P55", agent_model)
print("ZZZ_interaction_count")
print(interaction_count)

# model_test = get_list_positive_and_negative(history_log, "P55", agent_model)
#
# print("FINAL MODEL B")
# print(model_test.B)
