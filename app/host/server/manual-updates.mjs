/** Fork: StrataFork, its engine and Control are one package. Nothing updates on its own or from a release: a new version is installed by hand
 * (the person gets the installer from whoever distributes it), and the installer's engine is the one that runs (bundled-engine.mjs pins it). */
export const MANUAL_UPDATES = 'StrataFork, its engine and Control are one package: to update, install the new StrataFork version you were given. '
  + 'Nothing is downloaded or changed here.';
