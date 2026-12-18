"""
A sensitivity analysis. Takes a model, and amends it just slightly to see how the optimal result evolves.
"""

def sensitivity(c, cons, integ, bnds, res):

    # Step 1: Read the variable bounds into two arrays
    # Step 2: Fix the integer variables
    # Step 3: Put all constraints into one matrix
    # Step 4: Sort the rows into types
    # Step 5: Build the inputs linprog expects
    # Step 6: Solve LP
    # Step 7: Check if LP if equal to MILP
    # Step 8: Map the duals back to the original rows
    # Step 9: Compute the extras and return everything

    return