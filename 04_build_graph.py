"""Build transaction graph edges from card1, P_emaildomain, and addr1."""

import pandas as pd

DATA_DIR = "./data"


def build_edges(df, group_col, time_col, time_window, max_group_size=5000):
    df = df[[group_col, time_col, 'node_id']].copy()
    df = df[df[group_col].notna()]
    df = df[df[group_col] != 'unknown']
    df = df[df[group_col] != 0]
    df = df.sort_values([group_col, time_col])

    src_list = []
    dst_list = []

    groups = df.groupby(group_col)
    for _, group in groups:
        # Skip pathologically large groups (e.g. shared email domains like
        # gmail.com) that would explode the edge count without adding signal.
        if len(group) > max_group_size:
            continue
        times = group[time_col].values
        ids   = group['node_id'].values
        left  = 0
        for right in range(len(ids)):
            # move left pointer forward
            # so times[right] - times[left] <= time_window
            while times[right] - times[left] > time_window:
                left += 1
            # connect left to right (exclude self)
            for k in range(left, right):
                src_list.append(ids[k])
                dst_list.append(ids[right])

    return pd.DataFrame({'src': src_list, 'dst': dst_list})


def main():
    # Load both files
    nodes = pd.read_csv(f"{DATA_DIR}/node_features.csv")
    raw = pd.read_csv(f"{DATA_DIR}/merged_train.csv")

    # Sort by TransactionDT and reset index to get node_id
    raw = raw.sort_values("TransactionDT").reset_index(drop=True)
    nodes = nodes.sort_values("TransactionDT").reset_index(drop=True)
    raw["node_id"] = raw.index
    nodes["node_id"] = nodes.index

    # Build 3 sets of edges using raw merged_train.csv values
    # time_window = 86400 seconds (1 day)
    print("Building card1 edges...", flush=True)
    e1 = build_edges(raw, "card1", "TransactionDT", 86400)
    print(f"card1 edges: {len(e1)}", flush=True)

    print("Building email edges...", flush=True)
    e2 = build_edges(raw, "P_emaildomain", "TransactionDT", 86400)
    print(f"email edges: {len(e2)}", flush=True)

    print("Building addr1 edges...", flush=True)
    e3 = build_edges(raw, "addr1", "TransactionDT", 86400)
    print(f"addr1 edges: {len(e3)}", flush=True)

    # Combine and deduplicate
    all_edges = pd.concat([e1, e2, e3]).drop_duplicates()
    print(f"Total edges after dedup: {len(all_edges)}", flush=True)

    # Save
    all_edges.to_csv(f"{DATA_DIR}/edges.csv", index=False)
    print("Saved to data/edges.csv", flush=True)


if __name__ == "__main__":
    main()
