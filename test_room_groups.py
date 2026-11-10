import unittest
import numpy as np
from evaluate_room_groups import GROUPINGS,group_mapping,grouped_metrics


class GroupedRoomTests(unittest.TestCase):
    def test_every_vocabulary_partitions_nine_classes(self):
        for grouping in GROUPINGS.values():
            self.assertEqual(len(group_mapping(grouping)),9)
        with self.assertRaises(ValueError):
            group_mapping({"invalid":["Bedroom"]})

    def test_internal_confusion_becomes_correct_and_missing_stays_wrong(self):
        matrix=np.zeros((9,10),dtype=int)
        matrix[1,3]=4  # Livingroom predicted Dining.
        matrix[1,9]=2  # Missing nodes must not acquire a valid label.
        matrix[2,0]=3  # Kitchen predicted Bedroom remains wrong under 7 groups.
        result=grouped_metrics(matrix,GROUPINGS["conservative_7"],np.ones(9))
        self.assertEqual(result["num_nodes"],9)
        self.assertEqual(result["missing_nodes"],2)
        self.assertEqual(result["additional_correct_after_grouping"],4)
        self.assertAlmostEqual(result["accuracy"],4/9)

    def test_identity_grouping_reproduces_fine_accuracy(self):
        matrix=np.arange(90).reshape(9,10)
        result=grouped_metrics(matrix,GROUPINGS["original_9"],np.ones(9))
        self.assertAlmostEqual(result["accuracy"],np.trace(matrix[:,:9])/matrix.sum())
        self.assertEqual(result["additional_correct_after_grouping"],0)

    def test_majority_is_chosen_from_training_not_test(self):
        matrix=np.zeros((9,9),dtype=int)
        matrix[0,0]=9;matrix[2,2]=1
        train=np.ones(9);train[2]=100
        result=grouped_metrics(matrix,GROUPINGS["original_9"],train)
        self.assertEqual(result["training_majority_group"],"Kitchen")
        self.assertEqual(result["majority_accuracy_full_coverage"],0.1)


if __name__=="__main__":
    unittest.main()
