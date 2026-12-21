"""Analytic parameter and MAC estimates for the D000 arms (stdlib only).

Planning numbers, not measurements: the official report must use measured values.
Norms, activations and softmax are ignored. 1 MAC = 2 FLOPs.
Symbols follow docs/architecture.md.
"""
DU, KINDS, ROLES, TYPES = 64, 13, 3, 4   # id width, event/query kinds, roles, entity types
K = 8                                     # weight-tied rounds (update and readout)
N, N_INIT = 14, 10                        # entities (slots), initial-state events


def lin(a, b, bias=True):
    return a * b + (b if bias else 0)


def gru(x, h):                            # PyTorch GRUCell: two biases per gate
    return 3 * (x * h + h * h + 2 * h)


def shared(d):                            # event encoder + pointer/answer head, same in all arms
    enc = KINDS * d + TYPES * DU + ROLES * lin(DU, d, False) + lin(d, d)
    head = lin(d, d) + lin(d, DU) + DU    # MLP, projection to id space, NONE vector
    return enc + head


def read_loop(d):                         # Wq, Wk, Wv, Wz, Wo, GRU cell
    return lin(d, d, False) * 3 + lin(d + DU, d, False) * 2 + gru(d, d)


def slot_params(d):
    init = lin(DU, d)
    z0 = lin(3 * d + DU, d) + lin(d, d)   # [event; role; h_i; u_i], zeroed receiver part in POTATO-A
    write = 2 * lin(3 * d + DU, d)        # gate and candidate from [h_i; u_i; role_i; z]
    readout = lin(d, d) + read_loop(d)
    return shared(d) + ROLES * d + init + z0 + read_loop(d) + write + readout


def loop_macs(d, m, n, k):                # m workspaces reading n slots for k rounds
    kv = 2 * n * (d + DU) * d
    per_round = m * (2 * d * d + 2 * n * d + d * d + 6 * d * d)
    return kv + k * per_round


def slot_macs(d, events, m, n, k_read, k_update=K):
    z0 = m * ((3 * d + DU) * d + d * d)
    write = 2 * n * (3 * d + DU) * d
    return events * (z0 + loop_macs(d, m, n, k_update) + write) + loop_macs(d, 1, n, k_read)


def tf_params(d, layers):
    return layers * (4 * d * d + 8 * d * d + 9 * d)


def tf_macs(d, layers, length):           # causal attention: average half of the length
    return layers * length * (12 * d * d + length * d)


def transformer(d, layers, ev):
    return shared(d) + tf_params(d, layers), tf_macs(d, layers, ev + 1)


def rows(t):
    ev, ds, dt, dg = N_INIT + t, 160, 120, 280
    yield ("Transformer d=120 L=6", *transformer(dt, 6, ev))
    yield ("Transformer-L d=384 L=8", *transformer(384, 8, ev))
    yield "GRU d=280, 2 layers", shared(dg) + 2 * gru(dg, dg), (ev + 1) * 2 * 6 * dg**2
    p, m = transformer(dt, 5, ev)
    yield "Transformer+GRU d=120 L=5", p + gru(dt, dt), m + (ev + 1) * 6 * dt**2
    for name, ws, reads, upd in (("POTATO-A-U1 one workspace, 1 update", 1, K, 1),
                                 ("POTATO-A1 one workspace, 1 read", 1, 1, K),
                                 ("POTATO-A one workspace, K reads", 1, K, K),
                                 ("POTATO-C N unbound workspaces, K reads", N, K, K),
                                 ("POTATO-B1 N bound workspaces, 1 read", N, 1, K),
                                 ("POTATO-B N bound workspaces, K reads", N, K, K)):
        extra = N * ds if name.startswith("POTATO-C") else 0
        yield name, slot_params(ds) + extra, slot_macs(ds, ev, ws, N, reads, upd)


if __name__ == "__main__":
    for t in (8, 300):
        print(f"\nT={t} actions, {N_INIT} initial facts, N={N} slots, K={K}")
        for name, p, m in rows(t):
            print(f"{name:40s} {p/1e6:6.2f} M params {m/1e6:10.1f} M MACs/example")
