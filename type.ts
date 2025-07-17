type Node = {
    token: string;
    sequence: string;
    token_score: number;
    cumulative_score: number;
    children: Node[];
}

type Tree = {
    root: Node;
}

export type { Node, Tree };