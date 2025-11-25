"""
Generate synthetic event logs with known ground truth for testing.

Creates logs with different process patterns:
- Simple sequence
- Choice (XOR)
- Parallel (AND)
- Loop
- Complex combinations
"""

import argparse
import numpy as np
from pathlib import Path
from pm4py.objects.log.obj import EventLog, Trace, Event
import pm4py


def generate_sequential_log(n_traces: int = 100) -> EventLog:
    """Generate log with simple sequential pattern: A -> B -> C"""
    log = EventLog()
    
    for i in range(n_traces):
        trace = Trace()
        trace.attributes['concept:name'] = f'case_{i}'
        
        for j, activity in enumerate(['A', 'B', 'C']):
            event = Event()
            event['concept:name'] = activity
            event['time:timestamp'] = f'2024-01-01 {i:02d}:{j*5:02d}:00'
            event['org:resource'] = f'Resource_{activity}'
            trace.append(event)
        
        log.append(trace)
    
    return log


def generate_choice_log(n_traces: int = 100) -> EventLog:
    """Generate log with choice: A -> (B XOR C) -> D"""
    log = EventLog()
    
    for i in range(n_traces):
        trace = Trace()
        trace.attributes['concept:name'] = f'case_{i}'
        
        # A is common
        event = Event()
        event['concept:name'] = 'A'
        event['time:timestamp'] = f'2024-01-01 {i:02d}:00:00'
        trace.append(event)
        
        # Choice between B and C
        if np.random.random() < 0.5:
            event = Event()
            event['concept:name'] = 'B'
            event['time:timestamp'] = f'2024-01-01 {i:02d}:05:00'
            trace.append(event)
        else:
            event = Event()
            event['concept:name'] = 'C'
            event['time:timestamp'] = f'2024-01-01 {i:02d}:05:00'
            trace.append(event)
        
        # D is common
        event = Event()
        event['concept:name'] = 'D'
        event['time:timestamp'] = f'2024-01-01 {i:02d}:10:00'
        trace.append(event)
        
        log.append(trace)
    
    return log


def generate_parallel_log(n_traces: int = 100) -> EventLog:
    """Generate log with parallel pattern: A -> (B || C) -> D"""
    log = EventLog()
    
    for i in range(n_traces):
        trace = Trace()
        trace.attributes['concept:name'] = f'case_{i}'
        
        # A is first
        event = Event()
        event['concept:name'] = 'A'
        event['time:timestamp'] = f'2024-01-01 {i:02d}:00:00'
        trace.append(event)
        
        # B and C in parallel (random order)
        if np.random.random() < 0.5:
            # B then C
            event = Event()
            event['concept:name'] = 'B'
            event['time:timestamp'] = f'2024-01-01 {i:02d}:05:00'
            trace.append(event)
            
            event = Event()
            event['concept:name'] = 'C'
            event['time:timestamp'] = f'2024-01-01 {i:02d}:07:00'
            trace.append(event)
        else:
            # C then B
            event = Event()
            event['concept:name'] = 'C'
            event['time:timestamp'] = f'2024-01-01 {i:02d}:05:00'
            trace.append(event)
            
            event = Event()
            event['concept:name'] = 'B'
            event['time:timestamp'] = f'2024-01-01 {i:02d}:07:00'
            trace.append(event)
        
        # D is last
        event = Event()
        event['concept:name'] = 'D'
        event['time:timestamp'] = f'2024-01-01 {i:02d}:10:00'
        trace.append(event)
        
        log.append(trace)
    
    return log


def generate_loop_log(n_traces: int = 100) -> EventLog:
    """Generate log with loop: A -> (B -> C)* -> D"""
    log = EventLog()
    
    for i in range(n_traces):
        trace = Trace()
        trace.attributes['concept:name'] = f'case_{i}'
        
        # A is first
        event = Event()
        event['concept:name'] = 'A'
        event['time:timestamp'] = f'2024-01-01 {i:02d}:00:00'
        trace.append(event)
        
        # Loop B -> C (1-3 times)
        n_loops = np.random.randint(1, 4)
        for loop_idx in range(n_loops):
            event = Event()
            event['concept:name'] = 'B'
            event['time:timestamp'] = f'2024-01-01 {i:02d}:{5+loop_idx*10:02d}:00'
            trace.append(event)
            
            event = Event()
            event['concept:name'] = 'C'
            event['time:timestamp'] = f'2024-01-01 {i:02d}:{7+loop_idx*10:02d}:00'
            trace.append(event)
        
        # D is last
        event = Event()
        event['concept:name'] = 'D'
        event['time:timestamp'] = f'2024-01-01 {i:02d}:45:00'
        trace.append(event)
        
        log.append(trace)
    
    return log


def generate_complex_log(n_traces: int = 100) -> EventLog:
    """Generate complex log with multiple patterns"""
    log = EventLog()
    
    for i in range(n_traces):
        trace = Trace()
        trace.attributes['concept:name'] = f'case_{i}'
        
        time_offset = 0
        
        # Start
        event = Event()
        event['concept:name'] = 'Register'
        event['time:timestamp'] = f'2024-01-01 {i:02d}:{time_offset:02d}:00'
        trace.append(event)
        time_offset += 5
        
        # Choice 1: Regular or Express
        if np.random.random() < 0.7:
            # Regular path
            event = Event()
            event['concept:name'] = 'Examine'
            event['time:timestamp'] = f'2024-01-01 {i:02d}:{time_offset:02d}:00'
            trace.append(event)
            time_offset += 10
            
            # Choice 2: Approve or Reject
            if np.random.random() < 0.8:
                event = Event()
                event['concept:name'] = 'Approve'
                event['time:timestamp'] = f'2024-01-01 {i:02d}:{time_offset:02d}:00'
                trace.append(event)
            else:
                event = Event()
                event['concept:name'] = 'Reject'
                event['time:timestamp'] = f'2024-01-01 {i:02d}:{time_offset:02d}:00'
                trace.append(event)
                time_offset += 5
                
                # After reject, can resubmit (loop)
                if np.random.random() < 0.5:
                    event = Event()
                    event['concept:name'] = 'Resubmit'
                    event['time:timestamp'] = f'2024-01-01 {i:02d}:{time_offset:02d}:00'
                    trace.append(event)
                    time_offset += 5
                    
                    event = Event()
                    event['concept:name'] = 'Approve'
                    event['time:timestamp'] = f'2024-01-01 {i:02d}:{time_offset:02d}:00'
                    trace.append(event)
        else:
            # Express path (skip examination)
            event = Event()
            event['concept:name'] = 'Express_Approve'
            event['time:timestamp'] = f'2024-01-01 {i:02d}:{time_offset:02d}:00'
            trace.append(event)
        
        time_offset += 5
        
        # End (parallel payment and notification)
        if np.random.random() < 0.5:
            event = Event()
            event['concept:name'] = 'Payment'
            event['time:timestamp'] = f'2024-01-01 {i:02d}:{time_offset:02d}:00'
            trace.append(event)
            
            event = Event()
            event['concept:name'] = 'Notify'
            event['time:timestamp'] = f'2024-01-01 {i:02d}:{time_offset+2:02d}:00'
            trace.append(event)
        else:
            event = Event()
            event['concept:name'] = 'Notify'
            event['time:timestamp'] = f'2024-01-01 {i:02d}:{time_offset:02d}:00'
            trace.append(event)
            
            event = Event()
            event['concept:name'] = 'Payment'
            event['time:timestamp'] = f'2024-01-01 {i:02d}:{time_offset+2:02d}:00'
            trace.append(event)
        
        time_offset += 5
        
        event = Event()
        event['concept:name'] = 'Close'
        event['time:timestamp'] = f'2024-01-01 {i:02d}:{time_offset:02d}:00'
        trace.append(event)
        
        log.append(trace)
    
    return log


def main():
    parser = argparse.ArgumentParser(description='Generate synthetic event logs')
    parser.add_argument('--output', type=str, default='data/synthetic',
                        help='Output directory')
    parser.add_argument('--n_traces', type=int, default=100,
                        help='Number of traces per log')
    
    args = parser.parse_args()
    
    # Create output directory
    output_dir = Path(args.output)
    output_dir.mkdir(parents=True, exist_ok=True)
    
    print("="*60)
    print("Generating Synthetic Event Logs")
    print("="*60)
    
    logs = [
        ('sequential', generate_sequential_log, 'Simple sequence A->B->C'),
        ('choice', generate_choice_log, 'Choice pattern A->(B XOR C)->D'),
        ('parallel', generate_parallel_log, 'Parallel pattern A->(B||C)->D'),
        ('loop', generate_loop_log, 'Loop pattern A->(B->C)*->D'),
        ('complex', generate_complex_log, 'Complex multi-pattern process')
    ]
    
    for name, generator, description in logs:
        print(f"\nGenerating {name} log...")
        print(f"  Description: {description}")
        
        log = generator(args.n_traces)
        
        # Save as XES
        output_path = output_dir / f'{name}.xes'
        pm4py.write_xes(log, str(output_path))
        
        # Calculate statistics
        n_events = sum(len(trace) for trace in log)
        activities = set()
        for trace in log:
            for event in trace:
                activities.add(event['concept:name'])
        
        print(f"  ✓ Saved to {output_path}")
        print(f"  Traces: {len(log)}")
        print(f"  Events: {n_events}")
        print(f"  Activities: {sorted(activities)}")
    
    print("\n" + "="*60)
    print("Generation Complete!")
    print("="*60)
    print(f"\nGenerated {len(logs)} synthetic logs in {output_dir}")
    print("\nYou can now train on these logs:")
    print(f"  python src/train.py --log_path {output_dir}/sequential.xes")
    print(f"  python src/train.py --log_path {output_dir}/complex.xes")


if __name__ == '__main__':
    main()

