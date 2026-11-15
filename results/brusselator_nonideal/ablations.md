| Variant | what it removes | training conditions | b 3.2–3.7 | b 4.0–4.6 | a 1.3–1.5 (a and b outside training) | Turing regime (below the Hopf line) | 32×32 grid | parameters |
|---|---|---|---|---|---|---|---|---|
| Neural Chart | nothing (the method) | 3.5e-03 | 0.013 | 0.021 | 4.3e-03 | 1.8e-03 | 6.1e-03 | 5,994 |
| Neural Chart, virial excess free energy | the excess network: G is the quadratic form x^T B x / 2 with learned coefficients B | 6.0e-03 | 0.057 | 0.094 | 0.010 | 0.014 | 0.013 | 4,812 |
| Neural Chart, virial excess free energy, constant mobility per class | the excess network and g_theta: G is x^T B x / 2 and the mobility is one constant per hyperedge class | 4.4e-04 | 8.4e-04 | 9.6e-04 | 1.0e-03 | 1.1e-03 | 8.4e-04 | 11 |
