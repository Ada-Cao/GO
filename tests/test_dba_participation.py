"""DBA rotates sub-triggers across actual participation, not round numbers."""

import unittest
from unittest.mock import patch

import torch
from omegaconf import OmegaConf

from backfed.poisons import SquareDistributed


class DBAParticipationTests(unittest.TestCase):
    def setUp(self):
        device_patch = patch("torch.cuda.is_available", return_value=False)
        device_patch.start()
        self.addCleanup(device_patch.stop)

    def poison(self, client_id=0, malicious_clients=None):
        params = OmegaConf.create({
            "dataset": "CIFAR10", "poison_start_round": 2001,
            "malicious_clients": [0] if malicious_clients is None else malicious_clients,
        })
        return SquareDistributed(params, client_id=client_id, partition_seed=42)

    def test_single_client_with_four_round_gaps_covers_all_pieces(self):
        poison = self.poison()
        masks = []
        for expected_share, round_number in enumerate([2001, 2005, 2009, 2013]):
            poison.poison_update(client_id=0, server_round=round_number)
            self.assertEqual(poison.round_assignments, {0: expected_share})
            masks.append(poison.client_masks[0].clone())
        self.assertEqual(poison.participation_count, 4)
        self.assertTrue(torch.equal(sum(masks), poison.server_mask))

    def test_multiple_clients_continue_the_participation_sequence(self):
        poison = self.poison(malicious_clients=[0, 1, 2])
        poison.poison_update(0, 2001, selected_malicious_clients=[0, 2])
        self.assertEqual(poison.round_assignments, {0: 0, 2: 1})
        self.assertEqual(poison.participation_count, 2)
        poison.poison_update(1, 2077, selected_malicious_clients=[1, 0, 2])
        self.assertEqual(poison.round_assignments, {1: 2, 0: 3, 2: 0})
        self.assertEqual(poison.participation_count, 5)
        poison.poison_update(1, 2099)
        self.assertEqual(poison.round_assignments, {1: 1})
        self.assertEqual(poison.participation_count, 6)

    def test_server_and_peers_keep_counter_and_round_assignments(self):
        leader = self.poison(client_id=1, malicious_clients=[0, 1])
        leader.poison_update(1, 2001, selected_malicious_clients=[1, 0])
        resources = leader.get_shared_resources()
        server = self.poison(client_id=-1, malicious_clients=[0, 1])
        peer = self.poison(client_id=0, malicious_clients=[0, 1])
        for recipient in [server, peer]:
            recipient.update_shared_resources(resources)
            self.assertEqual(recipient.get_shared_resources(), resources)
            self.assertTrue(torch.equal(recipient.client_masks[0], leader.client_masks[0]))
        next_leader = self.poison(client_id=0, malicious_clients=[0, 1])
        next_leader.update_shared_resources(server.get_shared_resources())
        next_leader.poison_update(0, 2009, selected_malicious_clients=[0])
        self.assertEqual(next_leader.round_assignments, {0: 2})
        self.assertEqual(next_leader.participation_count, 3)
        self.assertEqual(server.participation_count, 2)

    def test_repeated_same_round_calls_do_not_advance_the_cycle(self):
        poison = self.poison(malicious_clients=[0, 1])
        poison.poison_update(0, 2001, selected_malicious_clients=[0, 1])
        expected = poison.get_shared_resources()
        original_masks = {client_id: mask.clone() for client_id, mask in poison.client_masks.items()}
        poison.poison_update(0, 2001, selected_malicious_clients=[0, 1])
        poison.poison_update(1, 2001)
        self.assertEqual(poison.get_shared_resources(), expected)
        self.assertTrue(all(torch.equal(original_masks[client_id], mask)
                            for client_id, mask in poison.client_masks.items()))
        peer = self.poison(client_id=1, malicious_clients=[0, 1])
        peer.update_shared_resources(expected)
        peer.poison_update(1, 2001, selected_malicious_clients=[0, 1])
        self.assertEqual(peer.get_shared_resources(), expected)


if __name__ == "__main__":
    unittest.main()
