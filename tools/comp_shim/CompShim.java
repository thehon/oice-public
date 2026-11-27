import aiinterface.AIInterface;
import informationcontainer.RoundResult;
import java.io.File;
import java.lang.reflect.InvocationTargetException;
import java.lang.reflect.Method;
import java.net.URL;
import java.net.URLClassLoader;
import java.util.ArrayList;
import java.util.Arrays;
import java.util.List;
import struct.FrameData;
import struct.GameData;
import struct.Key;

/** Loads a competition jar from ../comp_ais and forwards 7.1's AIInterface.
 *  getInformation(FrameData, boolean) calls the entry's two-argument form
 *  when the entry declares it, and the one-argument form otherwise.
 *  roundEnd is forwarded once: the game calls the RoundResult form, whose
 *  interface default would call the three-int form, so only one of those
 *  reaches the entry. */
public abstract class CompShim implements AIInterface {
    // The game loads data/ai/<Name>.jar in a new loader every game, so a
    // static field here is new every game too. The JVM-wide system
    // properties table outlives those loaders; the entry's loader is kept there.
    private static final java.util.Properties LOADERS = System.getProperties();
    private final String name;
    private final Object ai;
    private final Method initialize;
    private final Method getInformation;
    private final boolean getInformationTakesPlayer;
    private final Method processing;
    private final Method input;
    private final Method close;
    private final Method roundEnd3;
    private final Method roundEndResult;

    protected CompShim(String name) {
        this(name, false);
    }

    /** withDeps adds every jar in ../comp_ais/deps/&lt;name&gt;/ to this entry's loader only. */
    protected CompShim(String name, boolean withDeps) {
        this.name = name;
        try {
            // One loader per entry per JVM. JNI will not load a native library
            // into a second loader, so a second game in the same JVM (kept
            // opponent state) failed in nd4j's OpenBLAS load with a new loader.
            // The competition's own launcher also ran every game in one JVM.
            String key = "oice.compshim.loader." + name;
            URLClassLoader loader;
            synchronized (LOADERS) {
            // Only the entries with native deps are kept: the others get a new
            // loader each game, as the game gives a published jar, so their
            // statics do not carry from one game to the next.
            loader = withDeps ? (URLClassLoader) LOADERS.get(key) : null;
            if (loader == null) {
            File jar = new File("../comp_ais/" + name + ".jar");
            if (!jar.isFile()) {
                throw new IllegalStateException("missing " + jar.getPath());
            }
            List<URL> urls = new ArrayList<URL>();
            urls.add(jar.toURI().toURL());
            if (withDeps) {
                File dir = new File("../comp_ais/deps/" + name);
                File[] extra = dir.listFiles();
                if (extra == null) {
                    throw new IllegalStateException("missing " + dir.getPath());
                }
                Arrays.sort(extra);
                for (File file : extra) {
                    if (file.isFile() && file.getName().endsWith(".jar")) {
                        urls.add(file.toURI().toURL());
                    }
                }
            }
            loader = new URLClassLoader(urls.toArray(new URL[0]), CompShim.class.getClassLoader()) {
                @Override
                protected Class<?> loadClass(String className, boolean resolve) throws ClassNotFoundException {
                    synchronized (getClassLoadingLock(className)) {
                        // The game's own types stay on the parent loader. A jar
                        // that bundles an older struct.GameData would otherwise
                        // hide the method the forward calls.
                        if (fromGame(className)) {
                            return super.loadClass(className, resolve);
                        }
                        Class<?> loaded = findLoadedClass(className);
                        if (loaded == null) {
                            try {
                                loaded = findClass(className);
                            } catch (ClassNotFoundException missing) {
                                return super.loadClass(className, resolve);
                            }
                        }
                        if (resolve) {
                            resolveClass(loaded);
                        }
                        return loaded;
                    }
                }

                private boolean fromGame(String className) {
                    return className.startsWith("java.") || className.startsWith("javax.")
                        || className.startsWith("jdk.") || className.startsWith("struct.")
                        || className.startsWith("aiinterface.")
                        || className.startsWith("informationcontainer.")
                        || className.startsWith("enumerate.") || className.startsWith("setting.")
                        || className.startsWith("loader.") || className.startsWith("manager.")
                        || className.startsWith("simulator.");
                }
            };
            if (withDeps) {
                LOADERS.put(key, loader);
            }
            }
            }
            Class<?> type = loader.loadClass(name);
            this.ai = type.getDeclaredConstructor().newInstance();
            this.initialize = type.getMethod("initialize", GameData.class, boolean.class);
            Method twoArg = declared(type, "getInformation", FrameData.class, boolean.class);
            if (twoArg != null) {
                this.getInformation = twoArg;
                this.getInformationTakesPlayer = true;
            } else {
                this.getInformation = declared(type, "getInformation", FrameData.class);
                this.getInformationTakesPlayer = false;
                if (this.getInformation == null) {
                    throw new NoSuchMethodException(name + ".getInformation");
                }
            }
            this.processing = type.getMethod("processing");
            this.input = type.getMethod("input");
            this.close = type.getMethod("close");
            this.roundEnd3 = declared(type, "roundEnd", int.class, int.class, int.class);
            this.roundEndResult = declared(type, "roundEnd", RoundResult.class);
        } catch (Exception exc) {
            throw new RuntimeException("comp shim failed to load " + name, exc);
        }
    }

    /** The class's own method, walking superclasses. The interface default is not a hit. */
    private static Method declared(Class<?> type, String method, Class<?>... params) {
        for (Class<?> current = type; current != null && current != Object.class; current = current.getSuperclass()) {
            try {
                return current.getDeclaredMethod(method, params);
            } catch (NoSuchMethodException missing) {
                // keep walking
            }
        }
        return null;
    }

    private Object call(Method method, Object... args) {
        // nd4j finds its backend with ServiceLoader, which reads the thread's
        // context loader. The game's threads use the application loader, so
        // the jars on this entry's loader would be invisible.
        ClassLoader previous = Thread.currentThread().getContextClassLoader();
        Thread.currentThread().setContextClassLoader(ai.getClass().getClassLoader());
        try {
            return method.invoke(ai, args);
        } catch (InvocationTargetException exc) {
            Throwable cause = exc.getCause();
            if (cause instanceof RuntimeException) {
                throw (RuntimeException) cause;
            }
            if (cause instanceof Error) {
                throw (Error) cause;
            }
            throw new RuntimeException(cause);
        } catch (ReflectiveOperationException exc) {
            throw new RuntimeException(exc);
        } finally {
            Thread.currentThread().setContextClassLoader(previous);
        }
    }

    @Override
    public int initialize(GameData data, boolean player) {
        Object result = call(initialize, data, Boolean.valueOf(player));
        return result == null ? 0 : ((Integer) result).intValue();
    }

    @Override
    public void getInformation(FrameData frame, boolean player) {
        if (getInformationTakesPlayer) {
            call(getInformation, frame, Boolean.valueOf(player));
        } else {
            call(getInformation, frame);
        }
    }

    @Override
    public void processing() {
        call(processing);
    }

    @Override
    public Key input() {
        return (Key) call(input);
    }

    @Override
    public void close() {
        call(close);
    }

    @Override
    public void roundEnd(RoundResult result) {
        // The game calls this once per round (AIController). The interface
        // default would then call roundEnd(int, int, int). Forward only the
        // form the entry declares, and only once.
        if (roundEndResult != null && roundEnd3 == null) {
            noteRoundEnd();
            call(roundEndResult, result);
            return;
        }
        int[] hp = result.getRemainingHPs();
        roundEnd(hp[0], hp[1], result.getElapsedFrame());
    }

    @Override
    public void roundEnd(int hp1, int hp2, int frames) {
        if (roundEnd3 == null) {
            return;
        }
        noteRoundEnd();
        call(roundEnd3, Integer.valueOf(hp1), Integer.valueOf(hp2), Integer.valueOf(frames));
    }

    private void noteRoundEnd() {
        System.err.println("comp shim roundEnd " + name);
    }
}
