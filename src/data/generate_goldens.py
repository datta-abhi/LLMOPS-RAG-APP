from deepeval.synthesizer.synthesizer import Synthesizer
from deepeval.synthesizer.config import EvolutionConfig, FiltrationConfig,ContextConstructionConfig
from deepeval.synthesizer.types import Evolution
from dotenv import load_dotenv
from pathlib import Path

# load epi keys
load_dotenv()

# define path
ROOT_PATH = Path(__file__).parent
DATASET_PATH = ROOT_PATH/"datasets"
DOCS_PATH = ROOT_PATH/"cleaned_transcripts"

# function to get docs paths
def get_docs_path(directory_path: Path)-> list[str]:    
    """ Path must be string not Pathlib Path """
    return [path.as_posix() for path in list(directory_path.glob("*.txt"))]

# create configs for synthesizer
filtration_config = FiltrationConfig(synthetic_input_quality_threshold=0.6,
                                     max_quality_retries=2,
                                     critic_model='gpt-5-mini')

evolution_config = EvolutionConfig(num_evolutions=2,evolutions={Evolution.MULTICONTEXT:0.1,
                                                                Evolution.CONCRETIZING:0.3,
                                                                Evolution.CONSTRAINED:0.4,
                                                                Evolution.COMPARATIVE:0.2})

context_config = ContextConstructionConfig(critic_model="gpt-5.4-mini",
                                           max_contexts_per_document=2,
                                           context_quality_threshold=0.6,
                                           max_retries=2)

# create the synthesizer
synthesizer = Synthesizer(model = "gpt-5.4-mini",
                          filtration_config = filtration_config,
                          evolution_config = evolution_config 
                          )

# generate the goldens
goldens = synthesizer.generate_goldens_from_docs(document_paths = get_docs_path(DOCS_PATH),
                                                 include_expected_output = True,
                                                 max_goldens_per_context = 3,
                                                 context_construction_config = context_config)

# save the goldens
GOLDENS_DIR = DATASET_PATH/"goldens"
GOLDENS_DIR.mkdir(exist_ok=True, parents=True)

synthesizer.save_as(file_type = "json",
                    directory = GOLDENS_DIR.as_posix(),
                    file_name = "golden_dataset")