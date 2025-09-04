import json
import random

def split_json_data(json_file_path, output_member_path, output_nonmember_path, sample_size=5000):
    # Read the JSON file
    with open(json_file_path, 'r', encoding='utf-8') as file:
        data = json.load(file)

    # Check if there are enough entries to sample
    if len(data) < sample_size:
        raise ValueError(f"Insufficient data. Available: {len(data)}, Required: {sample_size}")

    # Randomly select 5000 entries
    random_sample = random.sample(data, sample_size)

    # Split into two groups: member and nonmember
    mid_point = sample_size // 2
    member_group = random_sample[:mid_point]
    nonmember_group = random_sample[mid_point:]

    # Write the member group to a JSON file
    with open(output_member_path, 'w', encoding='utf-8') as member_file:
        json.dump(member_group, member_file, indent=2, ensure_ascii=False)

    # Write the nonmember group to a JSON file
    with open(output_nonmember_path, 'w', encoding='utf-8') as nonmember_file:
        json.dump(nonmember_group, nonmember_file, indent=2, ensure_ascii=False)

    print(f"Split complete! Member data saved to: {output_member_path}, Nonmember data saved to: {output_nonmember_path}")


json_file_path = 'pixmo_qa_all.json'  # Replace with your JSON file path
output_member_path = 'pixmo_member.json'
output_nonmember_path = 'pixmo_nonmember.json'
split_json_data(json_file_path, output_member_path, output_nonmember_path)
