from rdkit import Chem
from rdkit.Chem import rdMolDescriptors

def formula(smi):
    return rdMolDescriptors.CalcMolFormula(Chem.MolFromSmiles(smi))

# Step 1 aspirin proposal
print(formula("CC(=O)O"), "+", formula("c1ccccc1"), "->", formula("CC(=O)Oc1ccccc1"))
# C2H4O2 + C6H6 -> C8H8O2 ; LHS = C8H10O2. H mismatch by 2.