-- A participant may carry the sampler seed its own turns are sent with.
-- NULL, every existing row's value, sends none: each request draws a fresh
-- random seed. The range is what every backend kind takes as a seed (a local
-- model's 32-bit seed, short of the value it reads as "random").

ALTER TABLE participant ADD COLUMN seed INTEGER CHECK (
    seed IS NULL OR seed BETWEEN 0 AND 4294967294
);
