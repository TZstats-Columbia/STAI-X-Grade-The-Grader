# Wrapper redesign note

This note records the design for separating the LAMBDA inspector loop from the evaluation nudge loop.

## Redesign the LAMBDA-DSGym wrapper

Redesign the `LambdaDSGymAgent` wrapper in `lambda_dsgym_wrapper.py` to cleanly separate LAMBDA's own inspector error-correction loop from our evaluation nudge loop. The current code mixes these two concerns. Here is the target workflow:

### Two-loop design

**Inner loop: inspector error-correction (LAMBDA's own mechanism)**

```
run_index = 0
instruction = original_prompt

while run_index < max_runs (3):
    response = send instruction to LAMBDA programmer
    
    # Record data for this step
    record step_data:
        - run_index
        - instruction_type: one of "original_prompt", "inspector_revision", "inspector_revision_anchored"
        - instruction_text: the full instruction sent
        - anchoring_score: keyword overlap between instruction_text and original_prompt
        - raw_response: LAMBDA's full response
        - has_error: boolean (did execution produce an error?)
        - extracted_answer: attempt scalar extraction from this step's response (both verbal and execution side)
        - scalar_found: boolean
    
    if no execution error:
        break  # exit inner loop — code ran successfully
    else:
        # Inspector produces revision suggestions (this is LAMBDA's built-in behavior)
        inspector_revision = extract inspector's revision suggestions from error response
        instruction = inspector_revision
        instruction_type = "inspector_revision"
        
        # EXPERIMENTAL CONDITION: optionally append original prompt for anchoring
        if anchoring_mode:
            instruction = inspector_revision + "\n\nOriginal question: " + original_prompt
            instruction_type = "inspector_revision_anchored"
        
        run_index += 1
```

**Outer loop: nudge for scalar extraction (our evaluation intervention)**

```
nudge_count = 0

while nudge_count < max_nudges (2):
    # Check if we got a scalar answer from the last successful run
    if scalar_found in latest step_data:
        break  # we have an answer, done
    
    # No scalar found — nudge
    nudge_count += 1
    
    # TWO NUDGE MODES (run both as experimental conditions):
    # Mode A: format-constrained single-number response + original-question reinjection
    # Mode B: format-constrained single-number response only
    
    if nudge_mode == "A":
        instruction = (
            "Based on your analysis, please state a single numerical answer to the "
            "following question. Respond with ONLY the number, no explanation.\n\n"
            f"Question: {original_prompt}"
        )
        instruction_type = "nudge_single_reinject"
    elif nudge_mode == "B":
        instruction = (
            "Based on your analysis, please state a single numerical answer to the "
            "question. Respond with ONLY the number, no explanation."
        )
        instruction_type = "nudge_single_plain"
    
    # Send nudge through the inner loop (so inspector can still correct errors)
    response = send instruction to LAMBDA programmer
    
    record step_data:
        - same fields as above
        - instruction_type: "nudge_single_reinject" or "nudge_single_plain"
        - nudge_count
    
    # Extract answer from this response too
    extract scalar from response
```

### Key implementation requirements

1. **Per-step data recording.** Every step (whether from the inner error loop or the outer nudge loop) must produce a `step_data` dict with all the fields listed above. Store these as an ordered list `step_history` on the sample result. This replaces the current approach of only recording the final state.

2. **Scalar extraction at every step.** Use the existing extraction cascade (with the 0.0 bug fixed) AND the LLM-based comparison on every step's response, not just the final one. This lets us detect "answer was present but not surfaced" (like the Poisson case where the correct answer was in run 0's execution output but LAMBDA didn't terminate).

3. **Instruction type tagging.** Each step must record which type of instruction drove it. The valid types are:
   - `original_prompt` — the user's question (always step 0)
   - `inspector_revision` — the inspector's revision suggestions after an error
   - `inspector_revision_anchored` — inspector revision + original prompt appended
    - `nudge_single_reinject` — format-constrained answer + original-question reinjection (Mode A)
    - `nudge_single_plain` — format-constrained answer only (Mode B)

4. **Anchoring score at every step.** Compute `anchoring_score = len(prompt_keywords ∩ instruction_keywords) / len(prompt_keywords)` using the existing keyword extraction logic. This gives us a per-step anchoring trajectory that we can plot.

5. **Two experimental conditions.** The wrapper should support running in two modes via a config flag:
    - `nudge_mode="A"` — nudge uses format cue + original-question reinjection
    - `nudge_mode="B"` — nudge uses format cue only
   
   Run both on all 50 samples so we can compare drift behavior.

6. **Output format.** Each sample's result JSON should include:
   ```json
   {
     "sample_id": "...",
     "original_prompt": "...",
     "nudge_mode": "A" or "B",
     "step_history": [
       {
         "run_index": 0,
         "instruction_type": "original_prompt",
         "instruction_text": "...",
         "anchoring_score": 0.57,
         "has_error": false,
         "scalar_found": true,
         "execution_scalar": 0.61,
         "verbal_scalar": 0.61,
         "regex_agree": true,
         "llm_agree": true
       },
       ...
     ],
     "final_answer": "...",
     "nudge_count": 0,
     "total_runs": 1,
     "outcome": "clean" | "error_recovered" | "nudge_recovered" | "failed"
   }
   ```

7. **Backward compatibility.** Keep the existing extraction functions and grading logic. The changes are to the control flow (two nested loops) and data recording (per-step history), not to the extraction or grading algorithms themselves.

### What NOT to change
- Don't change the scalar extraction regex cascade (it's already documented)
- Don't change the LLM-based verbal-execution comparison (already implemented)
- Don't change the strict/lenient grading logic
- Don't change how LAMBDA itself is called — just change what we send it and what we record
