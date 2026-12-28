import { registerModules } from './registry';
import { annModule } from './ann';
import { rnnModule } from './rnn';
import { lstmModule } from './lstm';

/**
 * Single registration point for all learning rooms.
 * Future rooms (e.g. CNN, Transformer) only need one folder and one line here.
 */
registerModules([annModule, rnnModule, lstmModule]);

export { getModules, getModuleById } from './registry';
