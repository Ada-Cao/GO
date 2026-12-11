"""Round-based learning rates for opt-in clean pretraining protocols."""


def a3fl_clean_learning_rate(server_round, initial_lr, target_lr, total_rounds):
    """Use A3FL FLer.get_lr's non-poisoned linear schedule.

    BackFed's round 1 corresponds to reference epoch 1. The reference runner's
    preliminary epochs -2, -1 and 0 are not added to the requested FL budget.
    The reference explicitly switches to 0.002 after epoch 1900.
    """
    if server_round < 1 or total_rounds <= 2:
        raise ValueError("A3FL clean scheduling needs round >= 1 and total_rounds > 2")
    if server_round > 1900:
        return 0.002
    halfway = total_rounds / 2.0
    if server_round <= halfway:
        increment = (target_lr - initial_lr) / (halfway - 1)
        learning_rate = server_round * increment + initial_lr - increment
    else:
        learning_rate = (server_round - halfway) * (-target_lr) / halfway + target_lr
    return max(learning_rate, 0.002)
