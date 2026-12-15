all_results = []

project = signac.get_project()
for job in project:
    try:
        with open(job.fn('signac_job_document.json'), 'r') as f:
            data = json.load(f)
            all_results.append(data)
    except FileNotFoundError:
        print(f"extracted_timestep_data.npz for job: {job.id}")

df = pd.DataFrame(all_results)
df.to_csv("aggregated_results.csv", index=False)
