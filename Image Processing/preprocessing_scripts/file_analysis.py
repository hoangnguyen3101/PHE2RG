import os

def analyze_files_in_folder(folder_path):
    """Analyze files in folder by modality"""
    # List files
    files = os.listdir(folder_path)

    # Extract CASE IDs by modality
    t1_cases = set()
    t2_cases = set()
    t2_space_cases = set()

    for f in files:
        if 't1' in f:
            case_id = f.split('_')[0]
            t1_cases.add(case_id)
        elif 't2_sPACE' in f:
            case_id = f.split('_')[0]
            t2_space_cases.add(case_id)
        elif 't2' in f:
            case_id = f.split('_')[0]
            t2_cases.add(case_id)

    # Calculate counts and intersections
    all_cases = t1_cases | t2_cases | t2_space_cases

    all_three = t1_cases & t2_cases & t2_space_cases
    t1_t2_only = (t1_cases & t2_cases) - t2_space_cases
    t1_t2space_only = (t1_cases & t2_space_cases) - t2_cases
    t2_t2space_only = (t2_cases & t2_space_cases) - t1_cases

    t1_only = t1_cases - t2_cases - t2_space_cases
    t2_only = t2_cases - t1_cases - t2_space_cases
    t2_space_only = t2_space_cases - t1_cases - t2_cases

    # Print results clearly
    print(f"Total unique cases: {len(all_cases)}")
    print(f"Cases with T1: {len(t1_cases)}")
    print(f"Cases with T2: {len(t2_cases)}")
    print(f"Cases with T2_space: {len(t2_space_cases)}\n")

    print(f"Cases with ALL (T1, T2, T2_space): {len(all_three)}")
    print(f"Cases with T1 + T2 only: {len(t1_t2_only)}")
    print(f"Cases with T1 + T2_space only: {len(t1_t2space_only)}")
    print(f"Cases with T2 + T2_space only: {len(t2_t2space_only)}\n")

    print(f"Cases with T1 ONLY: {len(t1_only)}")
    print(f"Cases with T2 ONLY: {len(t2_only)}")
    print(f"Cases with T2_space ONLY: {len(t2_space_only)}")