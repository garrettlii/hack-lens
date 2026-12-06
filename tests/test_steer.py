import numpy as np

from hack_lens.steer import deltas, direction


def test_direction_is_unit_and_points_from_control_to_concept():
    V = np.zeros((4, 3), np.float32)
    V[0], V[1] = [2, 0, 0], [4, 0, 0]    # concept rows
    V[2], V[3] = [0, 1, 0], [0, -1, 0]   # control rows, mean 0
    w = direction(V, [0, 1], [2, 3])
    np.testing.assert_allclose(w, [1, 0, 0])


def test_deltas_put_the_vector_on_the_input_of_the_layer():
    d = deltas(24, 15, np.ones(3, np.float32))
    assert len(d) == 24 and np.array(d[14]).tolist() == [1, 1, 1]
    assert all(x == 0.0 for i, x in enumerate(d) if i != 14)
