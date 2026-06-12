# MediX Agent Swarm Evaluation Report

Generated at: 2026-06-12T23:19:02
Python executable: `H:\Python3.10\Anaconda\envs\medix-swarm\python.exe`
LLM model: `glm-4.5-air`

## Summary

### Routing
```json
{
  "execution_mode": "route_only",
  "routing_pass": {
    "total": 30,
    "passed": 27,
    "failed": 3,
    "rate": 0.9
  },
  "mode_accuracy": {
    "total": 30,
    "passed": 27,
    "failed": 3,
    "rate": 0.9
  },
  "exact_agent_accuracy": {
    "total": 30,
    "passed": 27,
    "failed": 3,
    "rate": 0.9
  },
  "required_agent_coverage": {
    "total": 30,
    "passed": 30,
    "failed": 0,
    "rate": 1.0
  },
  "latency": {
    "single_agent": {
      "count": 17,
      "p50": 4.822,
      "p90": 5.903,
      "avg": 4.346,
      "max": 7.575
    },
    "swarm": {
      "count": 13,
      "p50": 6.131,
      "p90": 7.558,
      "avg": 5.896,
      "max": 9.349
    }
  }
}
```

## Sample Cases

### Routing
- `routing_001` passed=True
  - preview: route_only subtasks=1
- `routing_002` passed=True
  - preview: route_only subtasks=1
- `routing_003` passed=True
  - preview: route_only subtasks=1
- `routing_004` passed=True
  - preview: route_only subtasks=1
- `routing_005` passed=True
  - preview: route_only subtasks=1
